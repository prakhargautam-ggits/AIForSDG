"""Style audit of the manuscript text: AI-tell words, em-dashes, lists, bold labels, sentence lengths."""
import re, statistics
ROOT = __import__('os').environ.get('L2F_ROOT', '.') + '/paper'
txt = ''.join(open(f'{ROOT}/{f}.tex').read() for f in ['abstract', 'body_a', 'body_b', 'body_c'])
TELLS = ['moreover', 'furthermore', 'notably', 'importantly', 'crucially', 'delve', 'underscore', 'pivotal', 'robust',
         'comprehensive', 'landscape', 'in summary', 'in conclusion', 'leverag', 'seamless', 'realm', 'intricate',
         'paramount', 'tapestry', 'meticulous', 'showcase', 'additionally', 'it is worth noting', 'novel']
low = txt.lower()
hits = {w: len(re.findall(r'\b' + w, low)) for w in TELLS}
print('AI-tell hits:', {k: v for k, v in hits.items() if v})
print('em-dash:', txt.count('—') + txt.count('---'), '| \\item:', txt.count('\\item'), '| \\textbf:', len(re.findall(r'\\textbf', txt.split('\\section{Results}')[0])))
plain = re.sub(r'\\begin\{(table|figure)\*?\}.*?\\end\{(table|figure)\*?\}', ' ', txt, flags=re.S)
plain = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?', ' X ', plain)
sents = [s for s in re.split(r'(?<=[.!?])\s+', plain) if len(s.split()) > 3]
L = [len(s.split()) for s in sents]
print('sentences', len(L), 'mean len', round(statistics.mean(L), 1), 'sd', round(statistics.stdev(L), 1), 'min', min(L), 'max', max(L))
print('rhetorical ?:', plain.count('?'))
