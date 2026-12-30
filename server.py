"""Local HTTP API and browser demonstration. No external service is required."""
from __future__ import annotations
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
from lab_common import ROOT,read_json
from DiscoveryLab.model import Recommender


class Application:
    def __init__(self,discovery=None):
        self.discovery_path = Path(discovery or ROOT / 'DiscoveryLab/outputs/demo')
        self.recommender = Recommender.load(self.discovery_path / 'model')
        self.reports = {'discovery': read_json(self.discovery_path / 'metrics.json')}

    @lru_cache(maxsize=256)
    def recommendations(self,user,k,method,discovery,liked,film_language=None):
        results,candidates=self.recommender.recommend(user,k,method,discovery,list(liked),
                    max(k,self.recommender.metadata.get('candidates',100)),film_language=film_language)
        return {'results':results,'candidate_count':len(candidates),
                'data_kind':self.recommender.metadata['data_kind'],'user_id':user,
                'model_cutoff':self.recommender.metadata['cutoff']}

    def route(self,url):
        parsed=urlsplit(url);params=parse_qs(parsed.query,max_num_fields=20)
        def get(name,default):return params.get(name,[default])[0]
        if parsed.path=='/api/health':
            return {'status':'ok','models':['DiscoveryLab'],
                    'data_kinds':{k:v['data_kind'] for k,v in self.reports.items()}}
        if parsed.path=='/api/reports':return self.reports
        if parsed.path=='/api/catalog':
            return {'movies':[self.recommender.movies[int(i)] for i in self.recommender.ids],
                    'users':self.recommender.users[:100]}
        if parsed.path=='/api/recommend':
            k=int(get('k','10'))
            if not 1<=k<=50:raise ValueError('k must be between 1 and 50')
            liked=tuple(sorted(set(int(s) for s in get('liked','').split(',') if s.strip())))
            if len(liked)>100:raise ValueError('At most 100 liked movies')
            if any(i not in self.recommender.movies for i in liked):raise ValueError('Unknown liked movie ID')
            return self.recommendations(int(get('user','1')),k,get('method','pipeline'),float(get('discovery','0')),
                                        liked,get('film_language',None))
        raise KeyError('Unknown endpoint')


def handler_class(app):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if len(self.path)>8192:raise ValueError('URL too long')
                if urlsplit(self.path).path=='/':
                    payload=(ROOT/'web/index.html').read_bytes();status=200;kind='text/html; charset=utf-8'
                else:
                    payload=json.dumps(app.route(self.path),allow_nan=False).encode();status=200;kind='application/json'
            except (ValueError,TypeError) as error:
                payload=json.dumps({'error':str(error)}).encode();status=400;kind='application/json'
            except KeyError:
                payload=b'{"error":"Not found"}';status=404;kind='application/json'
            except Exception:
                payload=b'{"error":"Internal request failure"}';status=500;kind='application/json'
            self.send_response(status)
            self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(payload)))
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(payload)
        def log_message(self,format,*args):pass
    return Handler


def make_server(app,host='127.0.0.1',port=8765):
    return ThreadingHTTPServer((host,port),handler_class(app))


def main():
    parser=argparse.ArgumentParser(description='Serve the DiscoveryLab recommender locally')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--discovery',type=Path)
    args=parser.parse_args()
    try:app=Application(args.discovery)
    except FileNotFoundError:parser.exit(2,'Models missing. Run ./run.sh demo first, or supply a trained model directory with metrics.\n')
    server=make_server(app,port=args.port)
    print(f'DiscoveryLab is running at http://127.0.0.1:{server.server_port}',flush=True)
    print('Data provenance is shown in the UI and each API response. Ctrl-C to stop.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
