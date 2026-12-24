import requests,json,sys,time
d=json.load(open('metadata.json'))
for q in ['270-mV 6T SRAM Using Row-Based Dual-Phase','290-mV 3.34-MHz 6T SRAM With pMOS','484-fJ WriteCycle 650-fJ','28nm 8-Bit 32-GS/s DAC Achieving','9-bit 100-MS/s 1.46-mW Tri-Level SAR','SingularClip Preventing Spectral Collapse']:
 r=requests.get('https://api.openalex.org/works',params={'filter':'title.search:'+q,'per_page':2})
 for x in r.json()['results']:
  if x['doi']:
   k=x['doi'][16:]
   d[k]=[x['title'],x['publication_year'],[a['author']['display_name'] for a in x['authorships']]]
   print(k,d[k][:2])
 time.sleep(.4)
json.dump(d,open('metadata2.json','w'))
