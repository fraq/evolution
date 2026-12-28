"""Check leakage, raster measurement, OBJ export and sensitivity to scan pose."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from shape import ROOT, IDS, N, evaluate, dataset, fit
from mask import reconstruct, load_cases, write_obj, measure


def detrend(profiles):
    # Independent centering/shear removal in each view; no cross-view alignment.
    z = np.linspace(-1,1,N)
    slope = profiles.mean(axis=2)@z/(z@z)
    return profiles - slope[:,None,None]*z[None,:,None]


def raster(case):
    mask = np.zeros((N*10+20,500),dtype='uint8')
    px = case['length']/(N*10)
    for i, (left,right) in enumerate(case['front']):
        mask[10+i*10:20+i*10,round(left/px)+250:round(right/px)+250]=255
    return Image.fromarray(mask),px


if __name__=='__main__':
    cases = load_cases()
    assert [r['id'] for r in cases]==IDS and len(set(IDS))==20
    data = dataset(ROOT/'.local/vsd/Bones')
    computed, results = evaluate(data)
    for old,new in zip(cases,computed):
        for k in ('front','truth','base','pred','length','tibiaPred','tibia'):
            np.testing.assert_allclose(old[k],new[k],atol=0.00011)
    assert all(r['scores']['ridge']['dice']<=1 for r in results['subjects'])
    # Change both hidden outcomes, re-run every fit and compare held-out predictions.
    changed = [a.copy() for a in data]
    changed[1][0]+=15
    changed[3][0]*=1.1
    altered,modified=evaluate(changed)
    for key in ("base","pred","tibiaPred"):
        np.testing.assert_allclose(altered[0][key], computed[0][key])
    for key in ('size','ridge','mlp'):
        a = results['subjects'][0]['scores'][key]['tibia_ae_mm']
        b = modified['subjects'][0]['scores'][key]['tibia_ae_mm']
        assert np.isclose(abs(b-a),15) or np.isclose(a+b,15)
    for i in range(len(IDS)):
        train = np.arange(len(IDS))!=i
        model = fit(data[2][train],data[3][train],data[0][train],data[1][train])
        pred = model(data[2][i],data[0][i])['ridge']
        np.testing.assert_allclose(pred[:-1],np.ravel(cases[i]['pred']),atol=.00006)
    _, adjusted = evaluate([*data[:2],*map(detrend,data[2:])])
    print('Detrended MAE', {k:round(s['boundary_mae_mm'],3) for k,s in adjusted['summary'].items() if k!='mean'})
    print('Wins over size',sum(r['scores']['ridge']['boundary_mae_mm']<r['scores']['size']['boundary_mae_mm'] for r in results['subjects']))
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'demo.png'
        image,px = raster(cases[0])
        image.save(path)
        with Image.open(path) as im:
            front,side,length,tibia = reconstruct(im,px,cases[1:])
        assert np.max(np.abs(front-cases[0]['front']))<px
        assert abs(tibia-cases[0]['tibiaPred'])<1
        obj = path.with_suffix('.obj')
        write_obj(obj,front,side,length)
        assert obj.read_text().count('\nv ')==N*32
        print('Held-out synthetic PNG',length,tibia,'OBJ vertices',N*32)
    try:
        measure(Image.new('L',(120,120)),1)
        raise AssertionError('Blank mask accepted')
    except ValueError:
        pass
    print('PASS')
