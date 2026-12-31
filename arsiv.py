"""Windows libarchive ile sadece metin kaynakları bellekte oku. Arşivdeki adlarla dosya oluşturma."""
import ctypes as c
from pathlib import Path

def read():
    dll=c.WinDLL('archiveint.dll')
    P=c.c_void_p
    I=c.c_int
    S=c.c_char_p
    def fn(name,result,*args):
        f=getattr(dll,'archive_'+name)
        f.argtypes=args; f.restype=result
        return f
    lib=fn('read_new',P)()
    try:
        fn('read_support_format_all',I,P)(lib)
        fn('read_support_filter_all',I,P)(lib)
        err=fn('error_string',S,P)
        r=fn('read_open_filename',I,P,S,c.c_size_t)(lib,b'dis_veri/files.rar',65536)
        if r:raise IOError(err(lib))
        nextfile=fn('read_next_header',I,P,c.POINTER(P))
        path=fn('entry_pathname_w',c.c_wchar_p,P)
        getdata=fn('read_data',c.c_ssize_t,P,P,c.c_size_t)
        buf=c.create_string_buffer(65536)
        entry=P()
        while True:
            r=nextfile(lib,c.byref(entry))
            if r==1:break
            if r < -20:raise IOError(err(lib))
            name=path(entry)
            if not name or not name.endswith(('.py','_mapping.fact')):continue
            content=bytearray()
            while len(content)<3000000:
                n=getdata(lib,buf,len(buf))
                if n<0:raise IOError(err(lib))
                if not n:break
                content+=buf.raw[:n]
            if len(content)<3000000:yield name,content.decode('utf-8-sig','replace')
    finally:fn('read_free',I,P)(lib)
if __name__=='__main__':
    import csv
    data=dict(read())
    names={r['file'] for r in csv.DictReader(open('dis_veri/etiket.csv',encoding='utf-8-sig'))}
    print(len(data),len([n for n in data if n.endswith('.py')]),len(names & {n[6:-3] for n in data if n.endswith('.py')}))
    print(list(data)[:2],str(next(iter(data.values())))[:300])
    print([n for n in data if 'nagar' in n][:2])
