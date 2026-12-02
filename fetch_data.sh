#!/usr/bin/env bash
# Downloads the catalogs Kosmos reads at startup (~75 MB).
set -euo pipefail
cd "$(dirname "$0")/data"
curl -fL -o hygdata_v41.csv https://raw.githubusercontent.com/astronexus/HYG-Database/main/hyg/CURRENT/hygdata_v41.csv
curl -fL -o constellations.json https://raw.githubusercontent.com/Stellarium/stellarium/master/skycultures/modern/index.json
curl -fL -o NGC.csv https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/NGC.csv
# 2MASS Redshift Survey v2.4 (Huchra et al. 2012). Its terms ask that the files not be
# redistributed, so each install fetches it from the source; only the main table is kept.
tmp=$(mktemp -d)
curl -fL -o "$tmp/2mrs.tgz" http://tdc-www.harvard.edu/2mrs/2mrs_v240.tgz
tar xzf "$tmp/2mrs.tgz" -C "$tmp" --no-same-owner catalog/2mrs_1175_done.dat
mv "$tmp/catalog/2mrs_1175_done.dat" .
rm -rf "$tmp"
