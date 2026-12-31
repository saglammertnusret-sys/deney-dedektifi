import hashlib, json, threading, unittest, urllib.request, urllib.error
from pathlib import Path
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from baslat import Handler
from karar import run
from denetci.genis import analyze
from olc import read, rows, get
from nvidia_test import prepare
from qwen_test import parse
from veri import generate, check
from onar import repair

class Flow(unittest.TestCase):
    def test_old(self):
        src=Path('ornekler/iki_sizinti.py').read_text(encoding='utf-8-sig')
        self.assertEqual(analyze(src),[[14,'target'],[17,'scale']])
        self.assertEqual(analyze(repair(src)),[])
    def test_transformers(self):
        for typ,names in [('encode','LabelEncoder OneHotEncoder'),('text','CountVectorizer TfidfVectorizer'),('select','PCA'),('pipeline','Pipeline ColumnTransformer')]:
            for name in names.split():
                with self.subTest(name=name):
                    pre='obj='+name+'()\n'
                    split='a,b,c,d=train_test_split(X,y)\n'
                    self.assertEqual(analyze(pre+'X=obj.fit_transform(X)\n'+split),[[2,typ]])
                    self.assertEqual(analyze(pre+split+'a=obj.fit_transform(a)\nb=obj.transform(b)'),[])
                    self.assertIn([3,typ],analyze(pre+split+'b=obj.fit_transform(b)'))
    def test_single(self):
        self.assertEqual(analyze('X=pd.get_dummies(X)\na,b=train_test_split(X)'),[[1,'encode']])
        self.assertEqual(analyze('s=PCA()\ns.fit(X)\na,b=train_test_split(X)\na=s.transform(a)'),[[2,'select']])
    def test_validation(self):
        setup="p=train_test_split(X,y)\na,b,c,d=p\ne,f,g,h=train_test_split(a,c)\n"
        loop="for model in models:\n    score=model.score({}, {})"
        self.assertEqual(analyze(setup+loop.format('f','h')),[])
        self.assertIn([5,'tune'],analyze(setup+loop.format('b','d')))
        self.assertEqual(analyze(setup+'a,c=SMOTE().fit_resample(a,c)\nmodel.fit(a,c)'),[])
    def test_groupby(self):
        src="X['v']=df.groupby('city')['val']."
        split='\na,b,c,d=train_test_split(X,y)'
        for suffix,expected in [("transform('mean')",[[1,'aggregate']]),("shift(-1)",[[1,'time']]),("shift(1)",[])]:
            self.assertEqual(analyze(src+suffix+split),expected)
        self.assertEqual(analyze("g=df.groupby('city')\nX=g['val'].mean()\na,b=train_test_split(X)"),[[2,'aggregate']])
    def test_time_direction(self):
        self.assertEqual(analyze("X['v']=series.shift(periods=-2)\na,b=train_test_split(X)"),[[1,'time']])
    def test_model_output(self):
        with self.assertRaises(ValueError):parse('[[10,"target"]]','X=0')
        with self.assertRaises(ValueError):parse('[[1,"mystery"]]','X=0')
        self.assertEqual(parse('[]','X=0'),([],[]))
    def test_local(self):
        with patch('duzeltme_modeli.propose',side_effect=AssertionError),patch('qwen_test.predict_batch',side_effect=AssertionError):
            self.assertTrue(run(read(Path('ornekler/deneyler.json'))['target'])['main'])
    def test_degraded(self):
        with patch('qwen_test.predict_batch',side_effect=RuntimeError):
            out=run(read(Path('ornekler/deneyler.json'))['target'],'qwen')
            self.assertTrue(out['errors'])
            self.assertTrue(out['main'])
    def test_advice_warning(self):
        from oneri_kontrol import inspect_edit
        src=read(Path('ornekler/deneyler.json'))['scale']
        n,k=analyze(src)[0]
        self.assertTrue(inspect_edit(src,dict(line=n,kind=k,code='f(')))
        self.assertTrue(inspect_edit(src,dict(line=n,kind=k,code='x = not_defined.fit_transform(z)')))
        self.assertTrue(inspect_edit(src,dict(line=n,kind=k,code=src.splitlines()[n-1])))
    def test_advice_schema(self):
        from duzeltme_modeli import propose
        def response(line):
            note={'line':line,'kind':'scale','fix':'Eğitimde öğrenin.','code':'x = scaler.fit_transform(x)'}
            return {'choices':[{'message':{'content':json.dumps({'suggestions':[note]})}}]}
        with patch('duzeltme_modeli.api_key',return_value='offline'),patch('duzeltme_modeli.time.sleep'),patch('duzeltme_modeli.request_json') as call:
            result=propose('x=1',[])
            call.assert_not_called()
            call.return_value=response(5)
            self.assertTrue(propose('x=1',[[1,'scale']])['invalid'])
            call.return_value=response(1)
            self.assertEqual(len(propose('x=1',[[1,'scale']])['suggestions']),1)
    def test_cloud_gating(self):
        q={'notes':[],'pairs':[]}
        with patch('qwen_test.predict_batch',return_value=[q]),patch('duzeltme_modeli.propose',return_value={'suggestions':[]}) as call:
            samples=read(Path('ornekler/deneyler.json'))
            run(samples['clean'],'cloud')
            call.assert_not_called()
            run(samples['scale'],'cloud')
            call.assert_called_once()
    def test_saved(self):
        with patch('duzeltme_modeli.propose',side_effect=AssertionError) as cloud,patch('qwen_test.predict_batch',side_effect=AssertionError) as gpu:
            for k,src in read(Path('ornekler/deneyler.json')).items():
                r=run(src,'saved')
                self.assertIn('Kayıtlı Qwen',r['steps'])
                if k!='clean' and Path('ciktilar/oneriler.json').exists() and r['experiment']['id'] in get('oneriler'):
                    self.assertIn('Kayıtlı Nemotron',r['steps'])
            self.assertEqual(run('x=1','saved')['steps'],['Akış denetimi'])
            cloud.assert_not_called()
            gpu.assert_not_called()
    def test_demo(self):
        examples=read(Path('ornekler/deneyler.json'))
        self.assertEqual(len(examples),10)
        for k,src in examples.items():
            report=run(src)
            self.assertEqual(report['experiment']['kind'],k)
            self.assertEqual(report['remaining'],[])
            self.assertEqual(bool(report['corrected']),k!='clean')
    def test_reproducibility(self):
        data=generate()
        self.assertEqual(data,read(Path('egitim/ornekler.json')))
        check(data)
        self.assertEqual(hashlib.sha256(Path('egitim/ornekler.json').read_bytes()).hexdigest(),get('egitim_raporu')['veri_sha256'])
        self.assertEqual(len(prepare()),675)
    def test_records(self):
        for r in rows():
            output=run(r['source'])
            self.assertEqual(output['experiment']['id'],r['id'])
            self.assertEqual([[p['line'],p['kind']] for p in output['main']],r['answer'])
            self.assertFalse(output['remaining'])

class HTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.url='http://127.0.0.1:'+str(cls.server.server_port)
        cls.thread=threading.Thread(target=cls.server.serve_forever)
        cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
    def send(self,path,code,origin=None):
        h={'Content-Type':'application/json'}
        if origin:h['Origin']=origin
        req=urllib.request.Request(self.url+path,json.dumps(dict(code=code)).encode(),h)
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=45) as f:
            return json.load(f)
    def test_reject(self):
        for src in ['raise RuntimeError()',read(Path('ornekler/deneyler.json'))['target']+'\nprint(1)']:
            with self.assertRaises(urllib.error.HTTPError) as ctx:self.send('/deney',src)
            self.assertEqual(ctx.exception.code,400)
        with self.assertRaises(urllib.error.HTTPError) as ctx:self.send('/incele','X=1','https://example.org')
        self.assertEqual(ctx.exception.code,403)
    def test_run(self):
        src=read(Path('ornekler/deneyler.json'))['target']
        old=self.send('/incele',src)['experiment']
        new=self.send('/deney',src)
        for k in ('id','initial','fixed','warnings','after_flags'):
            self.assertEqual(old[k],new[k])
if __name__=='__main__':unittest.main()
