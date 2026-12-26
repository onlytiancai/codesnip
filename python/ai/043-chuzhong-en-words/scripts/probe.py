import requests, re, concurrent.futures
BASE='https://yyld.51jiaoxi.com'
pairs=set()
for g in ['qinianji','banianji','jiunianji']:
    r=requests.get(f'{BASE}/cz/{g}/',timeout=20); r.encoding='utf-8'
    pairs |= set(re.findall(r'/(qishang|qixia|bashang|baxia|jiushang|jiuxia|jiuquan)/([a-z0-9]+)/',r.text))
pairs=sorted(pairs)
def check(p):
    book,ver=p
    url=f'{BASE}/{book}/{ver}_danci.html'
    try:
        r=requests.get(url,timeout=25); r.encoding='utf-8'
        if r.status_code!=200: return (book,ver,'HTTP'+str(r.status_code),0,0)
        from bs4 import BeautifulSoup
        s=BeautifulSoup(r.text,'lxml')
        uls=[u for u in s.find_all('ul') if len(u.find_all('li',recursive=False))>10 and '小学英语' not in u.get_text()]
        n=sum(len(u.find_all('li',recursive=False)) for u in uls)
        return (book,ver,'OK',len(uls),n)
    except Exception as e:
        return (book,ver,'ERR:'+str(e)[:40],0,0)
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    res=list(ex.map(check,pairs))
for x in res: print(*x)
print('TOTAL words:',sum(x[4] for x in res),'OK:',sum(1 for x in res if x[2]=='OK'),'/',len(res))
