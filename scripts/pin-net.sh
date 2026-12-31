#!/usr/bin/env bash
# Pin the net now in nets/net.nnue as the one this source is built with, and 
# how to upload it. build.rs downloads the pinned net when it is missing.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=jshriver/erebus-networks
if command -v sha256sum >/dev/null; then sum="$(sha256sum < nets/net.nnue)"; else sum="$(shasum -a 256 < nets/net.nnue)"; fi
sum="${sum%% *}"
echo "$sum" > nets/net.sha256
name="net-${sum:0:12}.nnue"
echo "📌 Pinned ${sum:0:12} in nets/net.sha256"
echo "⬆️  Upload it before pushing this commit:"
echo "     cp nets/net.nnue /tmp/$name && gh release upload large /tmp/$name -R $REPO"
