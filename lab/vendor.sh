#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
prefix=.local/vendor
npm install --prefix "$prefix" --ignore-scripts --no-audit --no-fund --save-exact three@0.180.0 esbuild@0.25.12
cp lab/three-entry.js "$prefix"
"$prefix/node_modules/.bin/esbuild" "$prefix/three-entry.js" --bundle --format=iife --global-name=THREE --minify --outfile=lab/vendor/three.min.js
cp "$prefix/node_modules/three/LICENSE" lab/vendor/three-LICENSE.txt
