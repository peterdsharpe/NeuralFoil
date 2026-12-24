#!/bin/bash
# Build a parser-compatible XFoil 6.99 executable without root access.
# XFoil is GPL-2+ software by Mark Drela and Harold Youngren; this script downloads and patches
# its source, and nothing of it is part of NeuralFoil.
# Usage: build_xfoil.sh <workdir>
set -euo pipefail
WORKDIR="${1:?usage: build_xfoil.sh <workdir>}"
mkdir -p "$WORKDIR" && cd "$WORKDIR"

echo "=== Fetching XFoil source (Debian-patched: fixes vanilla 6.99 polar-format bugs) ==="
POOL="https://archive.ubuntu.com/ubuntu/pool/universe/x/xfoil"
for archive in xfoil_6.99.dfsg+1.orig.tar.gz xfoil_6.99.dfsg+1-3build1.debian.tar.xz; do
    # Under another name first, so that a rerun does not keep an interrupted download.
    if [ ! -f "$archive" ]; then
        curl -fsSL "$POOL/$archive" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
done
sha256sum --check --quiet << 'SUMS'
f5ece350981f35f7b5b4cef540c921ffad877b0942591efb88bad76cc08b597a  xfoil_6.99.dfsg+1.orig.tar.gz
100a2907d106e53b1de223d37ec1b5fa3c5302c81c44483b2cdb7bf938ff4b16  xfoil_6.99.dfsg+1-3build1.debian.tar.xz
SUMS
rm -rf Xfoil debian
tar xzf xfoil_6.99.dfsg+1.orig.tar.gz   # extracts to Xfoil/
tar xJf xfoil_6.99.dfsg+1-3build1.debian.tar.xz
cd Xfoil
echo "Applying Debian patches:"
while read -r patch_name; do
    [ -z "$patch_name" ] && continue
    case "$patch_name" in \#*) continue;; esac
    echo "  $patch_name"
    patch -p1 --silent < "../debian/patches/$patch_name"
done < ../debian/patches/series
# Match the polar columns expected by downstream parsers.
sed -i 's/^      NJPOL = 2$/      NJPOL = 1/' src/xfoil.f
grep -n "NJPOL = 1" src/xfoil.f
# Keep each polar header name in one whitespace-separated column.
python3 - << 'PATCH'
from pathlib import Path
f = Path("src/iopol.f")
s = f.read_text()
old_scalar = """         CALL STRIP(CPOLNAME(IP),NNAME) 
         NBLANK = MAX( (NFORM-NNAME+2)/2 , 0 )
C
         LINEL(KL+1+NBLANK:KL+NNAME+NBLANK) = CPOLNAME(IP)(1:NNAME)"""
new_scalar = """         CALL STRIP(CPOLNAME(IP),NNAME) 
         NNAME = MIN( NNAME , NFORM-1 )
C
         LINEL(KL+2:KL+1+NNAME) = CPOLNAME(IP)(1:NNAME)"""
assert old_scalar in s, "scalar header block not found"
s = s.replace(old_scalar, new_scalar)
old_surf = """         CALL STRIP(CPOLSNAME(JP),NNAME)
         NBLANK = MAX( (NFORM-NNAME-2)/2 , 0 )
C
         DO N = 1, NBL
           LINEL(KL+1+NBLANK:KL+4+NNAME+NBLANK) = 
     &      'Top_' // CPOLSNAME(JP)(1:NNAME)
           KL = KL + NFORM
C
           LINED(KD+2:KD+NFORM) = '--------------------------------'
           KD = KD + NFORM
C
           LINEL(KL+1+NBLANK:KL+4+NNAME+NBLANK) = 
     &      'Bot_' // CPOLSNAME(JP)(1:NNAME)"""
new_surf = """         CALL STRIP(CPOLSNAME(JP),NNAME)
         NNAME = MIN( NNAME , NFORM-5 )
C
         DO N = 1, NBL
           LINEL(KL+2:KL+5+NNAME) = 
     &      'Top_' // CPOLSNAME(JP)(1:NNAME)
           KL = KL + NFORM
C
           LINED(KD+2:KD+NFORM) = '--------------------------------'
           KD = KD + NFORM
C
           LINEL(KL+2:KL+5+NNAME) = 
     &      'Bot_' // CPOLSNAME(JP)(1:NNAME)"""
assert old_surf in s, "surface header block not found"
s = s.replace(old_surf, new_surf)
f.write_text(s)
print("iopol.f header writer patched")
PATCH
# Keep the polar header and rows aligned when callers send CINC after PACC.
sed -i 's/^      LCMINP = .FALSE.$/      LCMINP = .TRUE./' src/xfoil.f
sed -i 's/^       LCMINP = .NOT.LCMINP$/       LCMINP = .TRUE./' src/xoper.f
grep -n "LCMINP = .TRUE." src/xfoil.f src/xoper.f
# Restore the eight-column boundary-layer dump expected by the parser.
python3 - << 'PATCH2'
from pathlib import Path
f = Path("src/xoper.f")
s = f.read_text()
old_header = """     & '#    s        x        y     Ue/Vinf    Dstar     Theta ',
     & '     Cf       H'
     &,'       H*        P         m          K          tau         Di'"""
new_header = """     & '#    s        x        y     Ue/Vinf    Dstar     Theta ',
     & '     Cf       H'"""
assert old_header in s, "dump header not found"
s = s.replace(old_header, new_header)
old_row = """         WRITE(LU,8500) S(I), X(I), Y(I), UE, DS, TH, CF, HK
     &    , HS, TH*UE**2, DS*UE, TS*UE**3"""
new_row = """         WRITE(LU,8500) S(I), X(I), Y(I), UE, DS, TH, CF, HK"""
assert old_row in s, "dump row not found"
s = s.replace(old_row, new_row)
f.write_text(s)
print("xoper.f BL dump patched to 8 columns")
PATCH2
cd ..

echo "=== Fetching X11 headers (no root: apt-get download + dpkg-deb -x) ==="
mkdir -p debs prefix && cd debs
apt-get download libx11-dev libxcb1-dev libxau-dev libxdmcp-dev xorg-sgml-doctools x11proto-dev 2>/dev/null || \
    apt-get download libx11-dev x11proto-dev
for f in *.deb; do dpkg-deb -x "$f" ../prefix; done
cd ..
TRIPLET="$(gcc -dumpmachine)"
X11INC="$PWD/prefix/usr/include"
X11LIB="/usr/lib/$TRIPLET"
[ -f "$X11INC/X11/Xlib.h" ] || { echo "FATAL: X11 headers not extracted"; exit 1; }
[ -f "$X11LIB/libX11.so.6" ] || { echo "FATAL: no runtime libX11.so.6"; exit 1; }

echo "=== Building plotlib (libPlt) ==="
cd Xfoil/plotlib
cp config.make.gfortranDP config.make
make clean > /dev/null 2>&1 || true
make CC=gcc FC=gfortran \
    CFLAGS="-O2 -fcommon -fPIC -I$X11INC -DUNDERSCORE" \
    FFLAGS="-O2 -std=legacy -fPIC -fdefault-real-8" 2>&1 | tail -2
PLTLIB="$(ls "$PWD"/libPlt*.a | head -1)"
echo "plotlib: $PLTLIB"

echo "=== Building xfoil ==="
cd ../bin
make -f Makefile_gfortran xfoil \
    FC=gfortran \
    FFLAGS="-O2 -std=legacy -fdefault-real-8" \
    FFLOPT="-O2 -std=legacy -fdefault-real-8" \
    CFLAGS="-O2 -fcommon -DUNDERSCORE" \
    PLTOBJ="$PLTLIB" \
    PLTLIB="-L$X11LIB -l:libX11.so.6" \
    INSTALLCMD="true" 2>&1 | tail -3
cd ../..
cp Xfoil/bin/xfoil ./xfoil

echo "=== Smoke test ==="
# PLOP G turns the graphics off: without a display, opening a plot window ends XFoil.
printf "plop\ng\n\nnaca 0012\noper\nvisc 1e6\nalfa 5\n\nquit\n" | timeout 60 ./xfoil 2>&1 | grep -E "a =.*CL =" | tail -1
echo "BUILD OK: $WORKDIR/xfoil"
