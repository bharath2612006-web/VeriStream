#!/usr/bin/env sh
# Refreshes the public trust lists used to check C2PA signatures. They hold certificates, never private keys.
set -eu
cd "$(dirname "$0")/../public/trust"
C2PA=https://raw.githubusercontent.com/c2pa-org/conformance-public/main/trust-list
curl -fsSL "$C2PA/C2PA-TRUST-LIST.pem" -o c2pa.pem
curl -fsSL "$C2PA/C2PA-TSA-TRUST-LIST.pem" -o c2pa-tsa.pem
curl -fsSL https://trust.iptc.org/end-entity-list.pem -o iptc-news-publishers.pem
grep -c "BEGIN CERTIFICATE" ./*.pem
