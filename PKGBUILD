# Maintainer: Debdeep Dey <deecube>
pkgname=omafind-git
pkgver=0.1.0.r0.g0000000
pkgrel=1
pkgdesc="Spotlight and AI context/web search layer for Omarchy Linux powered by Vicinae"
arch=('x86_64')
url="https://github.com/deecube/omafind"
license=('MIT')
depends=('vicinae-bin' 'python' 'poppler' 'grim' 'imagemagick' 'tesseract' 'wl-clipboard')
makedepends=('git' 'cargo' 'nodejs' 'npm')
provides=('omafind')
conflicts=('omafind')
source=("git+${url}.git")
sha256sums=('SKIP')

pkgver() {
  cd "$srcdir/omafind"
  git describe --long --tags --abbrev=7 2>/dev/null | sed 's/^v//;s/\([^-]*-g\)/r\1/;s/-/./g' || printf "0.1.0.r%s.g%s" "$(git rev-list --count HEAD)" "$(git rev-parse --short=7 HEAD)"
}

build() {
  cd "$srcdir/omafind"
  cargo build --release --locked
  cd "$srcdir/omafind/extension"
  npm ci --legacy-peer-deps
  npm run build -- --out "$srcdir/built-extension"
}

package() {
  cd "$srcdir/omafind"
  install -Dm755 bin/omafind "$pkgdir/usr/share/omafind/bin/omafind"
  install -Dm755 target/release/omafind-engine "$pkgdir/usr/bin/omafind-engine"
  install -Dm755 install.sh "$pkgdir/usr/share/omafind/install.sh"
  install -Dm755 uninstall.sh "$pkgdir/usr/share/omafind/uninstall.sh"
  install -Dm644 integration/config/settings.omarchy.json "$pkgdir/usr/share/omafind/integration/config/settings.omarchy.json"
  install -Dm755 integration/hooks/20-vicinae-sync "$pkgdir/usr/share/omafind/integration/hooks/20-vicinae-sync"
  install -Dm755 integration/hooks/20-vicinae-font "$pkgdir/usr/share/omafind/integration/hooks/20-vicinae-font"
  install -Dm644 integration/themed/vicinae.toml.tpl "$pkgdir/usr/share/omafind/integration/themed/vicinae.toml.tpl"
  install -Dm644 integration/systemd/omafind-d.service "$pkgdir/usr/share/omafind/integration/systemd/omafind-d.service"
  install -Dm644 LICENSE "$pkgdir/usr/share/licenses/$pkgname/LICENSE"

  install -d "$pkgdir/usr/bin"
  ln -s /usr/share/omafind/bin/omafind "$pkgdir/usr/bin/omafind"

  install -d "$pkgdir/usr/share/omafind/extension-dist"
  cp -a "$srcdir/built-extension/." "$pkgdir/usr/share/omafind/extension-dist/"
}
