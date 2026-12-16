"""Build paper/refs.tex in order of first citation from lit/refs.md (verified entries only)."""
import re
ROOT = __import__('os').environ.get('L2F_ROOT', '.')
ent = {}
for line in open(f'{ROOT}/lit/refs.md'):
    m = re.match(r'^(\w+): (.*?)(?: \[[^\]]*\])?(?: — .*)?$', line.strip())
    if m: ent[m.group(1)] = m.group(2).strip()
order = []
for f in ['abstract', 'body_a', 'body_b', 'body_c']:
    try: s = open(f'{ROOT}/paper/{f}.tex').read()
    except FileNotFoundError: continue
    for grp in re.findall(r'\\cite\{([^}]*)\}', s):
        for k in grp.split(','):
            k = k.strip()
            if k not in order: order.append(k)
missing = [k for k in order if k not in ent]
assert not missing, missing
unused = [k for k in ent if k not in order]
def tex(s):
    s = re.sub(r'"([^"]+)"', r"``\1''", s)
    s = s.replace('&', '\\&').replace('–', '--').replace('ü', '{\\"u}').replace('é', "{\\'e}").replace('Ä', '{\\"A}')
    s = re.sub(r'doi: (\S+?)\.?$', r'doi: \\url{\1}.', s)
    return s
with open(f'{ROOT}/paper/refs.tex', 'w') as f:
    f.write('\\begin{thebibliography}{99}\n\\small\n')
    for k in order: f.write(f'\\bibitem{{{k}}} {tex(ent[k])}\n')
    f.write('\\end{thebibliography}\n')
print(len(order), 'refs; unused:', unused)
