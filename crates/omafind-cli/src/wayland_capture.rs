//! Zero-flash, zero-dependency native Wayland per-window capture via Hyprland's
//! `hyprland_toplevel_export_manager_v1` protocol + in-process grayscale/auto-invert PGM (`P5`)
//! preparation for fast, crisp Tesseract OCR.
//!
//! Copies the target window's offscreen compositor texture directly into an anonymous `memfd`
//! SHM buffer even when `omafind` is floating on top of it — zero window movement, zero flash,
//! zero occlusion, zero external `grim`/`magick` processes.

use std::ffi::CString;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

const WL_DISPLAY_ID: u32 = 1;
const WL_REGISTRY_ID: u32 = 2;
const WL_CALLBACK_ID: u32 = 3;
const WL_SHM_ID: u32 = 4;
const EXPORT_MGR_ID: u32 = 5;
const EXPORT_FRAME_ID: u32 = 6;
const WL_SHM_POOL_ID: u32 = 7;
const WL_BUFFER_ID: u32 = 8;

// DRM / Wayland SHM pixel formats
const WL_SHM_FORMAT_ARGB8888: u32 = 0;
const WL_SHM_FORMAT_XRGB8888: u32 = 1;
const WL_SHM_FORMAT_XBGR8888: u32 = 0x3432_4258; // 'XB24'
const WL_SHM_FORMAT_ABGR8888: u32 = 0x3432_4241; // 'AB24'

pub struct RawWindowFrame {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
    pub y_invert: bool,
    pub bytes: Vec<u8>,
}

fn wayland_socket_path() -> Option<PathBuf> {
    let display = std::env::var_os("WAYLAND_DISPLAY")?;
    let disp_path = PathBuf::from(&display);
    if disp_path.is_absolute() {
        return Some(disp_path);
    }
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")?;
    Some(PathBuf::from(runtime).join(disp_path))
}

fn pack_wl_string(s: &str, out: &mut Vec<u8>) {
    let bytes = s.as_bytes();
    let len_with_nul = (bytes.len() + 1) as u32;
    out.extend_from_slice(&len_with_nul.to_le_bytes());
    out.extend_from_slice(bytes);
    out.push(0);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

fn send_wl_msg(stream: &mut UnixStream, oid: u32, opcode: u16, payload: &[u8]) -> Result<(), String> {
    let size = (8 + payload.len()) as u16;
    let op_size: u32 = (opcode as u32) | ((size as u32) << 16);
    let mut pkt = Vec::with_capacity(size as usize);
    pkt.extend_from_slice(&oid.to_le_bytes());
    pkt.extend_from_slice(&op_size.to_le_bytes());
    pkt.extend_from_slice(payload);
    stream
        .write_all(&pkt)
        .map_err(|e| format!("Wayland write error: {e}"))
}

fn send_wl_msg_with_fd(
    stream: &UnixStream,
    oid: u32,
    opcode: u16,
    payload: &[u8],
    fd: i32,
) -> Result<(), String> {
    let size = (8 + payload.len()) as u16;
    let op_size: u32 = (opcode as u32) | ((size as u32) << 16);
    let mut pkt = Vec::with_capacity(size as usize);
    pkt.extend_from_slice(&oid.to_le_bytes());
    pkt.extend_from_slice(&op_size.to_le_bytes());
    pkt.extend_from_slice(payload);

    let mut iov = libc::iovec {
        iov_base: pkt.as_mut_ptr() as *mut libc::c_void,
        iov_len: pkt.len(),
    };

    // Properly aligned control message buffer for one SCM_RIGHTS fd.
    let cmsg_space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<i32>() as u32) } as usize;
    let mut cmsg_buf = vec![0u8; cmsg_space];

    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = cmsg_space;

    unsafe {
        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        if cmsg.is_null() {
            return Err("Failed constructing SCM_RIGHTS control header".into());
        }
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<i32>() as u32) as usize;
        std::ptr::copy_nonoverlapping(
            &fd as *const i32 as *const u8,
            libc::CMSG_DATA(cmsg),
            std::mem::size_of::<i32>(),
        );
    }

    let sent = unsafe { libc::sendmsg(stream.as_raw_fd(), &msg, 0) };
    if sent < 0 {
        return Err(format!(
            "Wayland sendmsg(SCM_RIGHTS) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

struct EventReader<'a> {
    stream: &'a mut UnixStream,
    buf: Vec<u8>,
}

impl<'a> EventReader<'a> {
    fn new(stream: &'a mut UnixStream) -> Self {
        Self {
            stream,
            buf: Vec::with_capacity(8192),
        }
    }

    fn next_event(&mut self) -> Result<(u32, u16, Vec<u8>), String> {
        loop {
            if self.buf.len() >= 8 {
                let oid = u32::from_le_bytes(self.buf[0..4].try_into().unwrap());
                let op_sz = u32::from_le_bytes(self.buf[4..8].try_into().unwrap());
                let op = (op_sz & 0xffff) as u16;
                let sz = (op_sz >> 16) as usize;
                if sz < 8 {
                    return Err("Malformed Wayland event header".into());
                }
                if self.buf.len() >= sz {
                    let payload = self.buf[8..sz].to_vec();
                    self.buf.drain(..sz);
                    if oid == WL_DISPLAY_ID && op == 0 {
                        let code = if payload.len() >= 8 {
                            u32::from_le_bytes(payload[4..8].try_into().unwrap())
                        } else {
                            0
                        };
                        return Err(format!("Wayland protocol error (code {code})"));
                    }
                    return Ok((oid, op, payload));
                }
            }
            let mut tmp = [0u8; 8192];
            let n = self
                .stream
                .read(&mut tmp)
                .map_err(|e| format!("Wayland read error: {e}"))?;
            if n == 0 {
                return Err("Wayland compositor closed connection".into());
            }
            self.buf.extend_from_slice(&tmp[..n]);
        }
    }
}

struct MemfdGuard {
    fd: i32,
}

impl Drop for MemfdGuard {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

fn create_shm_memfd(size: usize) -> Result<MemfdGuard, String> {
    let name = CString::new("omafind_wl_shm").map_err(|e| e.to_string())?;
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!(
            "memfd_create failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let guard = MemfdGuard { fd };
    let rc = unsafe { libc::ftruncate(guard.fd, size as libc::off_t) };
    if rc != 0 {
        return Err(format!(
            "ftruncate failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(guard)
}

/// Captures the exact offscreen Wayland buffer of a Hyprland window identified by its hex address
/// (e.g. `"0x5578024741d0"`). Works with zero flash even when `omafind` floats over the window.
pub fn capture_hyprland_window_buffer(address_hex: &str) -> Result<RawWindowFrame, String> {
    let clean_hex = address_hex.trim().trim_start_matches("0x").trim_start_matches("0X");
    let handle_u64 =
        u64::from_str_radix(clean_hex, 16).map_err(|_| format!("Invalid window address: {address_hex}"))?;
    let handle_u32 = (handle_u64 & 0xffff_ffff) as u32;

    let sock_path = wayland_socket_path().ok_or_else(|| "WAYLAND_DISPLAY unavailable".to_string())?;
    let mut stream =
        UnixStream::connect(&sock_path).map_err(|e| format!("Wayland connect failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1500)));

    // wl_display.get_registry(2) + wl_display.sync(3)
    send_wl_msg(&mut stream, WL_DISPLAY_ID, 1, &WL_REGISTRY_ID.to_le_bytes())?;
    send_wl_msg(&mut stream, WL_DISPLAY_ID, 0, &WL_CALLBACK_ID.to_le_bytes())?;

    let mut has_shm = false;
    let mut has_export = false;
    let mut pending_binds: Vec<Vec<u8>> = Vec::new();

    {
        let mut reader = EventReader::new(&mut stream);
        loop {
            let (oid, op, pkt) = reader.next_event()?;
            if oid == WL_REGISTRY_ID && op == 0 && pkt.len() >= 12 {
                let global_name = u32::from_le_bytes(pkt[0..4].try_into().unwrap());
                let str_len = u32::from_le_bytes(pkt[4..8].try_into().unwrap()) as usize;
                let padded = (str_len + 3) & !3;
                if pkt.len() >= 8 + padded + 4 && str_len > 0 {
                    let iface = String::from_utf8_lossy(&pkt[8..8 + str_len - 1]);
                    let ver =
                        u32::from_le_bytes(pkt[8 + padded..12 + padded].try_into().unwrap());
                    if iface == "wl_shm" && !has_shm {
                        has_shm = true;
                        let mut p = Vec::new();
                        p.extend_from_slice(&global_name.to_le_bytes());
                        pack_wl_string("wl_shm", &mut p);
                        p.extend_from_slice(&1u32.to_le_bytes());
                        p.extend_from_slice(&WL_SHM_ID.to_le_bytes());
                        pending_binds.push(p);
                    } else if iface == "hyprland_toplevel_export_manager_v1" && !has_export {
                        has_export = true;
                        let mut p = Vec::new();
                        p.extend_from_slice(&global_name.to_le_bytes());
                        pack_wl_string("hyprland_toplevel_export_manager_v1", &mut p);
                        p.extend_from_slice(&ver.min(2).to_le_bytes());
                        p.extend_from_slice(&EXPORT_MGR_ID.to_le_bytes());
                        pending_binds.push(p);
                    }
                }
            } else if oid == WL_CALLBACK_ID && op == 0 {
                break;
            }
        }
    }

    if !has_shm || !has_export {
        return Err("Compositor does not advertise hyprland_toplevel_export_manager_v1".into());
    }
    for bind_payload in pending_binds {
        send_wl_msg(&mut stream, WL_REGISTRY_ID, 0, &bind_payload)?;
    }

    // hyprland_toplevel_export_manager_v1.capture_toplevel(frame=6, overlay_cursor=0, handle=u32)
    let mut cap_payload = Vec::with_capacity(12);
    cap_payload.extend_from_slice(&EXPORT_FRAME_ID.to_le_bytes());
    cap_payload.extend_from_slice(&0u32.to_le_bytes());
    cap_payload.extend_from_slice(&handle_u32.to_le_bytes());
    send_wl_msg(&mut stream, EXPORT_MGR_ID, 0, &cap_payload)?;

    let mut chosen_fmt: Option<(u32, u32, u32, u32)> = None;
    let mut y_invert = false;

    {
        let mut reader = EventReader::new(&mut stream);
        loop {
            let (oid, op, pkt) = reader.next_event()?;
            if oid == EXPORT_FRAME_ID {
                match op {
                    0 if pkt.len() >= 16 => {
                        // buffer(format, width, height, stride)
                        let fmt = u32::from_le_bytes(pkt[0..4].try_into().unwrap());
                        let w = u32::from_le_bytes(pkt[4..8].try_into().unwrap());
                        let h = u32::from_le_bytes(pkt[8..12].try_into().unwrap());
                        let stride = u32::from_le_bytes(pkt[12..16].try_into().unwrap());
                        if matches!(
                            fmt,
                            WL_SHM_FORMAT_ARGB8888
                                | WL_SHM_FORMAT_XRGB8888
                                | WL_SHM_FORMAT_ABGR8888
                                | WL_SHM_FORMAT_XBGR8888
                        ) {
                            chosen_fmt = Some((fmt, w, h, stride));
                        }
                    }
                    2 if pkt.len() >= 4 => {
                        // flags(flags)
                        let flags = u32::from_le_bytes(pkt[0..4].try_into().unwrap());
                        y_invert = (flags & 1) != 0;
                    }
                    4 => return Err("Compositor failed window capture".into()),
                    6 => break, // buffer_done
                    _ => {}
                }
            }
        }
    }

    let (format, width, height, stride) =
        chosen_fmt.ok_or_else(|| "Compositor offered no SHM buffer format".to_string())?;
    if width == 0 || height == 0 || stride < width * 4 {
        return Err("Invalid captured buffer dimensions".into());
    }
    let byte_size = (stride as usize)
        .checked_mul(height as usize)
        .filter(|&sz| sz > 0 && sz <= 64 * 1024 * 1024)
        .ok_or_else(|| "Captured buffer size out of safe bounds".to_string())?;

    let memfd = create_shm_memfd(byte_size)?;

    // wl_shm.create_pool(pool_id=7, fd, size)
    let mut pool_payload = Vec::with_capacity(8);
    pool_payload.extend_from_slice(&WL_SHM_POOL_ID.to_le_bytes());
    pool_payload.extend_from_slice(&(byte_size as i32).to_le_bytes());
    send_wl_msg_with_fd(&stream, WL_SHM_ID, 0, &pool_payload, memfd.fd)?;

    // wl_shm_pool.create_buffer(buffer_id=8, offset=0, width, height, stride, format)
    let mut buf_payload = Vec::with_capacity(24);
    buf_payload.extend_from_slice(&WL_BUFFER_ID.to_le_bytes());
    buf_payload.extend_from_slice(&0i32.to_le_bytes());
    buf_payload.extend_from_slice(&(width as i32).to_le_bytes());
    buf_payload.extend_from_slice(&(height as i32).to_le_bytes());
    buf_payload.extend_from_slice(&(stride as i32).to_le_bytes());
    buf_payload.extend_from_slice(&format.to_le_bytes());
    send_wl_msg(&mut stream, WL_SHM_POOL_ID, 0, &buf_payload)?;

    // hyprland_toplevel_export_frame_v1.copy(buffer=8, ignore_damage=1)
    let mut copy_payload = Vec::with_capacity(8);
    copy_payload.extend_from_slice(&WL_BUFFER_ID.to_le_bytes());
    copy_payload.extend_from_slice(&1i32.to_le_bytes());
    send_wl_msg(&mut stream, EXPORT_FRAME_ID, 0, &copy_payload)?;

    {
        let mut reader = EventReader::new(&mut stream);
        loop {
            let (oid, op, pkt) = reader.next_event()?;
            if oid == EXPORT_FRAME_ID {
                match op {
                    2 if pkt.len() >= 4 => {
                        let flags = u32::from_le_bytes(pkt[0..4].try_into().unwrap());
                        y_invert = (flags & 1) != 0;
                    }
                    3 => break, // ready
                    4 => return Err("Compositor failed copying window frame".into()),
                    _ => {}
                }
            }
        }
    }

    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            byte_size,
            libc::PROT_READ,
            libc::MAP_SHARED,
            memfd.fd,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(format!(
            "mmap captured buffer failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, byte_size) };
    let bytes = slice.to_vec();
    unsafe {
        libc::munmap(ptr, byte_size);
    }

    // Politely destroy protocol objects before dropping the socket.
    let _ = send_wl_msg(&mut stream, EXPORT_FRAME_ID, 1, &[]);
    let _ = send_wl_msg(&mut stream, WL_BUFFER_ID, 0, &[]);
    let _ = send_wl_msg(&mut stream, WL_SHM_POOL_ID, 1, &[]);

    Ok(RawWindowFrame {
        width,
        height,
        stride,
        format,
        y_invert,
        bytes,
    })
}

/// Converts raw captured Wayland pixels directly in-process to an OCR-optimized binary PGM (`P5`):
/// - Automatically detects dark mode (`mean luma < 128`) and inverts to dark-text-on-white
/// - Contrast-stretches dynamically for crisp glyph edges
/// - Handles HiDPI scaling cleanly (no bloaty 2x ImageMagick subprocesses or PNG decode/encode!)
pub fn frame_to_ocr_pgm(frame: &RawWindowFrame) -> Vec<u8> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let stride = frame.stride as usize;
    let is_bgr = matches!(
        frame.format,
        WL_SHM_FORMAT_ARGB8888 | WL_SHM_FORMAT_XRGB8888
    );

    let pixel_luma = |x: usize, y: usize| -> u8 {
        let src_y = if frame.y_invert { h - 1 - y } else { y };
        let off = src_y * stride + x * 4;
        if off + 3 >= frame.bytes.len() {
            return 255;
        }
        let (r, g, b) = if is_bgr {
            (frame.bytes[off + 2], frame.bytes[off + 1], frame.bytes[off])
        } else {
            (frame.bytes[off], frame.bytes[off + 1], frame.bytes[off + 2])
        };
        // Fast integer Rec.601 luma: (77*R + 150*G + 29*B) >> 8
        ((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as u8
    };

    // Fast sampled pass to determine dark-mode vs light-mode + dynamic range.
    let step_x = (w / 120).max(1);
    let step_y = (h / 90).max(1);
    let mut sum: u64 = 0;
    let mut count: u64 = 0;
    let mut min_v: u8 = 255;
    let mut max_v: u8 = 0;
    for y in (0..h).step_by(step_y) {
        for x in (0..w).step_by(step_x) {
            let l = pixel_luma(x, y);
            sum += l as u64;
            count += 1;
            min_v = min_v.min(l);
            max_v = max_v.max(l);
        }
    }
    let mean = sum.checked_div(count).unwrap_or(255);
    let invert = mean < 128;

    // Smart target sizing: upscale small 1x windows (<1100px wide) by 1.5x for cleaner OCR;
    // keep crisp HiDPI windows (1100..2600px) 1:1; downscale huge 4K buffers to 2400px max.
    let (out_w, out_h) = if w < 1100 {
        ((w * 3) / 2, (h * 3) / 2)
    } else if w > 2600 {
        let out_w = 2400usize;
        let out_h = (h * out_w) / w;
        (out_w, out_h)
    } else {
        (w, h)
    };

    let range = (max_v.saturating_sub(min_v)).max(1) as u32;
    let stretch = (24..235).contains(&range);

    let header = format!("P5\n{out_w} {out_h}\n255\n");
    let mut pgm = Vec::with_capacity(header.len() + out_w * out_h);
    pgm.extend_from_slice(header.as_bytes());

    for oy in 0..out_h {
        let sy = (oy * h) / out_h;
        for ox in 0..out_w {
            let sx = (ox * w) / out_w;
            let mut l = pixel_luma(sx, sy);
            if stretch {
                let adj = l.saturating_sub(min_v) as u32;
                l = ((adj * 255) / range).min(255) as u8;
            }
            if invert {
                l = 255 - l;
            }
            pgm.push(l);
        }
    }
    pgm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_mode_frame_auto_inverts_to_clean_pgm() {
        // 4x2 Tokyo Night dark background (#1a1b26 -> BGRA [0x26, 0x1b, 0x1a, 0xff])
        // with one bright white text pixel at (1, 0).
        let mut bytes = vec![0u8; 4 * 2 * 4];
        for px in bytes.as_chunks_mut::<4>().0 {
            *px = [0x26, 0x1b, 0x1a, 0xff];
        }
        bytes[4..8].copy_from_slice(&[0xff, 0xff, 0xff, 0xff]);

        let frame = RawWindowFrame {
            width: 4,
            height: 2,
            stride: 16,
            format: WL_SHM_FORMAT_ARGB8888,
            y_invert: false,
            bytes,
        };
        let pgm = frame_to_ocr_pgm(&frame);
        let header = b"P5\n6 3\n255\n"; // <1100px upscaled 1.5x -> 6x3
        assert!(pgm.starts_with(header));
        let pixels = &pgm[header.len()..];
        assert_eq!(pixels.len(), 18);
        // Background became white (255), bright text pixel became dark (0)!
        assert_eq!(pixels[0], 255);
        assert!(pixels.contains(&0));
    }
}
