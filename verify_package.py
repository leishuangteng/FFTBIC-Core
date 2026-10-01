"""Verify packaged hashes, dataset consistency and bundled forward imports; no training."""
from pathlib import Path
import ast, csv, hashlib, importlib.util, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'01_Data_and_Processed/01_Processed_For_DeepLearning'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def run():
    rows=list(csv.DictReader((ROOT/'FILE_MANIFEST.csv').open(encoding='utf-8-sig')))
    for r in rows:
        p=ROOT/r['path']
        assert p.stat().st_size==int(r['bytes']), r['path']
        assert digest(p)==r['sha256'],r['path']
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'))
    counts={}; split_ids={}; sample_keys={}
    for mode in ('realspace','kspace'):
        for split,expected in [('train',1556),('val',238),('test',221)]:
            with np.load(DATA/'strict_split'/mode/(split+'.npz'),allow_pickle=True) as d:
                idx=d['full_dataset_index']; assert len(idx)==expected
                counts[mode+'/'+split]=len(idx)
                assert d['bic_spectrum'].shape==(expected,2001)
                assert np.isfinite(d['bic_spectrum']).all()
                if mode=='realspace': split_ids[split]=set(idx.tolist());sample_keys[split]=idx.copy()
                else: assert np.array_equal(sample_keys[split],idx)
                for k in d.files:
                    if 'record' in k and d[k].dtype.kind in 'OUS':
                        assert not any(str(v)=='DAN231' for v in d[k].ravel())
    assert not split_ids['train'] & split_ids['val']
    assert not split_ids['train'] & split_ids['test']
    assert not split_ids['val'] & split_ids['test']
    assert set.union(*split_ids.values())==set(range(2015))
    for rel in ('03_DeepLearning/code/run_four_model_strict_current2015.py',
                '02_Kspace_Channels/code/extratrees_againbic_pixel_to_low_order_channels_lnq_20260916.py',
                '02_Kspace_Channels/02_With_Variables/07_CD_CGamma_OLS_SR_p1_20260915/code/fit_cd_cgamma_peak_lnq_ols_sr_p1_20260915.py',
                '03_DeepLearning/03_Inverse_Design/01_Spectrum_Kspace_Real_vs_Direct_7structures_67_Strict_20260915/code/train_inverse_reconstruction_7structures_67_strict.py',
                '03_DeepLearning/01_BIC_Window/Four_Model_Strict_Current2015_20260914_seed20260717/code/extract_strict_four_model_lnq_errors.py'):
        spec=importlib.util.spec_from_file_location('package_check_'+Path(rel).stem,ROOT/rel)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        root=getattr(module,'PROJECT_ROOT',getattr(module,'PROJECT',None))
        assert root==ROOT,rel
    fwd=ROOT/'03_DeepLearning/01_BIC_Window/Four_Model_Strict_Current2015_20260914_seed20260717/audit'
    inv=ROOT/'03_DeepLearning/03_Inverse_Design/01_Spectrum_Kspace_Real_vs_Direct_7structures_67_Strict_20260915/audit'
    assert len(list(fwd.glob('*_test_predictions.npz')))==20
    assert len(list(inv.glob('*_test_predictions.npz')))==3
    report={'status':'passed','python_executable':sys.executable,'manifest_files':len(rows),'total_MiB':round(sum(int(r['bytes']) for r in rows)/1024**2,2),'split_counts':counts,'sha256_verified':True,'python_syntax_and_imports_verified':True,'training_rerun':False,'forward_predictions':20,'inverse_predictions':3}
    (ROOT/'PACKAGE_CHECK.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':run()
