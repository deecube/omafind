# Maintainer: Debdeep Dey <deecube>
pkgname=omafind-git
pkgver=0.8.0.r0.g0000000
pkgrel=1
pkgdesc="Privacy-first personal knowledge engine, native Rust TUI/CLI, and MCP server for Omarchy Linux"
arch=('x86_64')
url="https://github.com/deecube/omafind"
license=('MIT')
depends=('poppler' 'slurp' 'grim' 'tesseract' 'tesseract-data-eng' 'wl-clipboard' 'libsecret')
optdepends=(
  'ollama: Local private_local AI synthesis and dense vector embeddings'
  'python: Only required for Hyprland bindings merge during omafind install'
)
makedepends=('git' 'cargo')
provides=('omafind')
conflicts=('omafind')
source=("git+${url}.git")
sha256sums=('SKIP')

pkgver() {
  cd "$srcdir/omafind"
  git describe --long --tags --abbrev=7 2>/dev/null | sed 's/^v//;s/\([^-]*-g\)/r\1/;s/-/./g' || printf "0.8.0.r%s.g%s" "$(git rev-list --count HEAD)" "$(git rev-parse --short=7 HEAD)"
}

build() {
  cd "$srcdir/omafind"
  cargo build --release --bins --locked
}

package() {
  cd "$srcdir/omafind"
  install -Dm755 bin/omafind "$pkgdir/usr/share/omafind/bin/omafind"
  install -Dm755 target/release/omafind-cli "$pkgdir/usr/bin/omafind-cli"
  install -Dm755 target/release/omafind-d "$pkgdir/usr/bin/omafind-d"
  install -Dm755 install.sh "$pkgdir/usr/share/omafind/install.sh"
  install -Dm755 uninstall.sh "$pkgdir/usr/share/omafind/uninstall.sh"
  install -Dm644 integration/systemd/omafind-d.service "$pkgdir/usr/share/omafind/integration/systemd/omafind-d.service"
  install -Dm644 integration/systemd/omafind-d.service "$pkgdir/usr/lib/systemd/user/omafind-d.service"
  sed -i 's|%h/.local/bin/omafind-d|/usr/bin/omafind-d|g' "$pkgdir/usr/lib/systemd/user/omafind-d.service"
  install -Dm644 LICENSE "$pkgdir/usr/share/licenses/$pkgname/LICENSE"

  install -d "$pkgdir/usr/bin"
  ln -s /usr/share/omafind/bin/omafind "$pkgdir/usr/bin/omafind"
}
