set -ex
cd /w; curl -sSL --fail -o data.zip https://omnomnom.vision.rwth-aachen.de/data/Dynamic3DGaussians/data.zip; ls -l data.zip; python3 -m zipfile -l data.zip | grep football | grep -v '/ims/\|/seg/' | head; mkdir -p pano; python3 - <<'P'
import zipfile
z=zipfile.ZipFile('/w/data.zip')
for n in z.namelist():
    if 'football' in n and '..' not in n and not n.startswith('/'):z.extract(n,'/w/pano')
P
echo DATA-DONE
