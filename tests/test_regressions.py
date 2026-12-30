"""Regression checks for leakage, ranking contracts, artifacts, and APIs."""
import json
import io
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError
import numpy as np
from lab_common import ROOT,ndcg,recall
from DiscoveryLab.data import split
from DiscoveryLab.model import Recommender


class EvaluationContracts(unittest.TestCase):
    def test_recall_does_not_double_count_duplicates(self):
        self.assertEqual(recall([1,1,2],{1,2,3},3),2/3)

    def test_ndcg_ideal_and_wrong_order(self):
        self.assertEqual(ndcg(['a','b'],{'a':1.,'b':.1},2),1.)
        self.assertLess(ndcg(['b','a'],{'a':1.,'b':.1},2),1.)

    def test_temporal_boundary_is_half_open(self):
        rows=np.array([[1,1,5,9],[1,2,5,10],[1,3,5,19],[1,4,5,20]],dtype=float)
        history,future=split(rows,10,20)
        self.assertEqual(history[:,3].tolist(),[9])
        self.assertEqual(future[:,3].tolist(),[10,19])

    def test_future_catalog_items_are_not_available(self):
        movies={i:{'movieId':i,'title':str(i),'genres':'Drama'} for i in [1,2,3]}
        model=Recommender(movies,np.array([[1,1,5,0],[2,2,5,0]],dtype=float))
        self.assertNotIn(3,model.ids)
        results,_=model.recommend(1,1,'popularity',candidates=1)
        self.assertEqual([r['movieId'] for r in results],[2])

@unittest.skipUnless((ROOT/'DiscoveryLab/outputs/demo/model/model.json').exists(), 'Run ./run.sh demo --quick first')
class ModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec=Recommender.load(ROOT/'DiscoveryLab/outputs/demo/model')

    def test_recommendations_exclude_history_and_explicit_likes(self):
        for method in ('popularity','content','mf','pipeline'):
            result,_=self.rec.recommend(1,10,method,.3,liked=[2,3])
            ids=[r['movieId'] for r in result]
            self.assertFalse(set(ids)&(self.rec.seen[1]|{2,3}))
            self.assertEqual(len(ids),len(set(ids)))

    def test_cold_start_is_finite_and_excludes_selected_items(self):
        result,_=self.rec.recommend(-999,10,liked=[1,7])
        self.assertEqual(len(result),10)
        self.assertTrue(all(np.isfinite(r['score']) for r in result))
        self.assertFalse({1,7}&{r['movieId'] for r in result})

    def test_no_history_pipeline_uses_popularity_without_empty_genre_ties(self):
        pipeline,candidates=self.rec.recommend(-999,10,'pipeline',candidates=40)
        baseline,_=self.rec.recommend(-999,10,'popularity')
        self.assertEqual([r['movieId'] for r in pipeline],[r['movieId'] for r in baseline])
        self.assertEqual(len(candidates),40)

    def test_invalid_inference_arguments(self):
        with self.assertRaises(ValueError):self.rec.recommend(1,discovery=float('nan'))

    def test_artifact_reload_preserves_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rec.save(Path(tmp)/'rec',self.rec.metadata)
            restored=Recommender.load(Path(tmp)/'rec')
            self.assertEqual(self.rec.recommend(1)[0],restored.recommend(1)[0])

    def test_like_insertion_order_does_not_change_profiles(self):
        path=ROOT/'DiscoveryLab/outputs/movielens-small/model'
        model=Recommender.load(path) if (path/'model.json').exists() else self.rec
        user=model.users[0]
        before=model.features(user).copy()
        original=model.likes[user]
        try:
            model.likes[user]=set(reversed(sorted(original)))
            np.testing.assert_array_equal(before,model.features(user))
        finally:model.likes[user]=original

    def test_corrupted_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            self.rec.save(path,self.rec.metadata)
            with (path/'embeddings.npz').open('ab') as stream:stream.write(b'corrupted')
            with self.assertRaisesRegex(ValueError,'checksum'):
                Recommender.load(path)


@unittest.skipUnless((ROOT/'DiscoveryLab/outputs/demo/metrics.json').exists(),'Run ./run.sh demo --quick first')
class APIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from server import Application
        cls.app=Application()

    def test_all_application_routes(self):
        self.assertEqual(self.app.route('/api/health')['status'],'ok')
        self.assertEqual(len(self.app.route('/api/reports')),1)
        self.assertEqual(len(self.app.route('/api/recommend?user=1&k=5')['results']),5)
        self.assertGreater(len(self.app.route('/api/catalog')['movies']),0)

    def test_api_rejects_invalid_requests(self):
        for route in ['/api/recommend?k=500','/api/recommend?liked=9999999']:
            with self.assertRaises(ValueError):self.app.route(route)
        with self.assertRaises(KeyError):self.app.route('/api/not-found')

    def test_http_response_and_error_status(self):
        from server import make_server
        try:server=make_server(self.app,port=0)
        except PermissionError:self.skipTest('Execution sandbox does not permit listening sockets')
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base+'/api/health',timeout=5) as r:
                self.assertEqual(r.status,200);self.assertEqual(json.load(r)['status'],'ok')
            with urlopen(base+'/',timeout=5) as r:self.assertIn(b'DiscoveryLab',r.read())
            with self.assertRaises(HTTPError) as caught:urlopen(base+'/api/recommend?k=-1',timeout=5)
            self.assertEqual(caught.exception.code,400)
            with self.assertRaises(HTTPError) as caught:urlopen(base+'/unknown',timeout=5)
            self.assertEqual(caught.exception.code,404)
        finally:server.shutdown();server.server_close();thread.join(timeout=5)

    def test_http_handler_without_a_listening_socket(self):
        from server import handler_class
        class Connection:
            def __init__(self,path):
                self.input=io.BytesIO(f'GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'.encode())
                self.output=bytearray()
            def makefile(self,*args):return self.input
            def sendall(self,data):self.output.extend(data)
        for path,status in [('/',200),('/api/health',200),('/api/recommend?k=-1',400),('/missing',404)]:
            connection=Connection(path)
            handler_class(self.app)(connection,('127.0.0.1',12345),object())
            response=bytes(connection.output)
            self.assertIn(f' {status} '.encode(),response.split(b'\r\n')[0])
            self.assertIn(b'Content-Length:',response)
            if path=='/':self.assertIn(b'DiscoveryLab',response)


if __name__=='__main__':unittest.main()
