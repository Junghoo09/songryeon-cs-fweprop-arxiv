import requests,json,time,xml.etree.ElementTree as ET,numpy as np,hashlib
ids='2102.11174 2412.06464 2502.10297 2411.12537 2407.04620 2506.05233 2006.07232 2305.15947 2208.04933 2605.22791 1703.04200 2308.11958 1910.01526 2210.14431 2103.05787'.split()
data={}
r=requests.get('https://export.arxiv.org/api/query',params=dict(id_list=','.join(ids),max_results=30))
for x in ET.fromstring(r.content).findall('{*}entry'):
 k=x.findtext('{*}id').split('/')[-1].split('v')[0]
 data[k]=[' '.join(x.findtext('{*}title').split()),x.findtext('{*}published')[:4],[a.findtext('{*}name') for a in x.findall('{*}author')],x.findtext('{*}summary')]
print(len(data),set(ids)-data.keys())
for doi in '10.1109/5.542410 10.1587/elex.18.20210157 10.1109/ASSCC.2017.8240242 10.1109/ISSCC42614.2022.9731546 10.1109/jssc.2009.2032624 10.1109/tcsi.2021.3080042 10.1073/pnas.2111821118 10.7554/eLife.43299 10.1038/nn.4401 10.1038/s41586-024-07711-7'.split():
 r=requests.get('https://api.openalex.org/works/https://doi.org/'+doi)
 if r.ok:
  x=r.json()
  data[doi]=[x['title'],x['publication_year'],[a['author']['display_name'] for a in x['authorships']]]
 print(doi,r.status_code)
 time.sleep(.25)
json.dump(data,open('metadata.json','w'))
m=json.load(open('data_arxiv/ptb_manifest.json'))['ptb_test.npy']
np.save('data_arxiv/ptb_test.npy',np.frombuffer(requests.get(m['source_url']).content.replace(b'\r\n',b'\n'),dtype=np.uint8)[:120000])
assert hashlib.sha256(open('data_arxiv/ptb_test.npy','rb').read()).hexdigest()==m['sha256']
