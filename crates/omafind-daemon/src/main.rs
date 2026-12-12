//! Thin `omafind-d` binary wrapper delegating synchronously to `omafind_daemon::cli::run_cli`
//! so Cargo never re-monomorphizes the daemon + connector async future graph a second time.

fn main() {
    std::process::exit(omafind_daemon::cli::run_cli());
}
