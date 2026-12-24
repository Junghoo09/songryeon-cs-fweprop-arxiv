import requests,concurrent.futures,json
def get(q):
 u='https://api.crossref.org/works'
 r=requests.get(u+'/'+q if q.startswith('10.') else u,params={} if q.startswith('10.') else {'query.title':q,'rows':1},timeout=20)
 if not r.ok:return [q,r.status_code]
 x=r.json()['message']
 if 'items' in x:x=x['items'][0]
 return [x.get('title'),x['DOI'],x['published']['date-parts'][0][0]]
qs=['10.1109/5.542410','10.1587/elex.18.20210157','10.1109/ASSCC.2017.8240242','10.1109/ISSCC42614.2022.9731546','A 12 bit 2.9 GS/s DAC With IM3 -60 dBc Beyond 1 GHz in 65 nm CMOS','A Charge-Domain Scalable-Weight In-Memory Computing Macro With Dual-SRAM Architecture for Precision-Scalable DNN Accelerators','10.1073/pnas.2111821118','10.7554/eLife.43299','10.1038/nn.4401','10.1038/s41586-024-07711-7','Online learning of long-range dependencies','Continual Learning Through Synaptic Intelligence','10.1109/TCSI.2021.3080042']
with concurrent.futures.ThreadPoolExecutor(3) as ex:
 for row in ex.map(get,qs):print(json.dumps(row))
