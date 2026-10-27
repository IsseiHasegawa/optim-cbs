#!/usr/bin/env bash
# Build the Japanese Beamer deck with LuaLaTeX (two passes for TOC/refs/frame numbers).
set -u
cd "$(dirname "$0")"
for i in 1 2; do
  lualatex -interaction=nonstopmode -halt-on-error talk_ja.tex > build.log 2>&1 || { echo "lualatex failed (pass $i); see build.log"; grep -n -A3 '^!' talk_ja.log | head -40; exit 1; }
done
rm -f talk_ja.aux talk_ja.nav talk_ja.out talk_ja.snm talk_ja.toc talk_ja.vrb
echo "built talk_ja.pdf"
