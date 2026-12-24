import sys,time,json,requests,xml.etree.ElementTree as ET
for q in sys.argv[1:]:
 for url in ['http://export.arxiv.org/api/query','https://export.arxiv.org/api/query','https://api.openalex.org/works']:
  a='arxiv' in url
  rec=dict(q=q,url=url)
  try:
   r=requests.get(url,params=dict(search_query='all:"'+q+'" AND submittedDate:[202001010000 TO 202612312359]',max_results=8) if a else {'search':q,'filter':'from_publication_date:2020-01-01,to_publication_date:2026-12-31','per_page':8,'select':'title,doi,publication_year'},timeout=10)
   rec['status']=r.status_code
   if r.ok:rec['hits']=[(x.findtext('{*}title'),x.findtext('{*}id')) for x in ET.fromstring(r.content).findall('{*}entry')] if a else r.json()['results']
   else:rec['error']=r.text[:120]
  except Exception as e:rec['error']=str(e)[:180]
  with open('scout_api.jsonl','a',encoding='utf8') as f:print(json.dumps(rec,ensure_ascii=False),file=f)
  print(q,url,rec.get('status'),len(rec.get('hits',[])))
  if a:time.sleep(3.2)
