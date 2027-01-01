# Zet elk pakket ook als losse zinnen neer: zin/<stem>-<taal>/<beginpunt>.ogg. De opslagdienst levert geen betrouwbare stukjes uit een groot bestand.
import glob, json, os, shutil
for p in sorted(glob.glob('pak/*.bin')):
    n = os.path.basename(p)[:-4]; d = 'zin/' + n; b = open(p, 'rb').read(); at = 0
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for k in json.load(open(p[:-4] + '.json'))['n']:
        assert b[at:at + 4] == b'OggS', (n, at)
        open(f'{d}/{at}.ogg', 'wb').write(b[at:at + k]); at += k
    assert at == len(b), n
