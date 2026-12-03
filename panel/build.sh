#!/bin/zsh
# Builds Speller panel (Panel.app) with the Command Line Tools only and ad-hoc signs it.
set -e
cd "$(dirname "$0")"
APP=build/Panel.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp Info.plist "$APP/Contents/Info.plist"
cp Resources/AtkinsonHyperlegibleNext.ttf Resources/OFL.txt "$APP/Contents/Resources/"
swiftc -O -target arm64-apple-macos14.0 -swift-version 5 \
  -framework SwiftUI -framework AppKit -framework CoreText -framework CoreMotion -framework Network \
  Sources/*.swift -o "$APP/Contents/MacOS/Panel"
codesign --force --sign - "$APP"
echo "Built $APP"
