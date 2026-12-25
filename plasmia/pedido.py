"""Entende o que a pessoa escreveu ou marcou: nome em portugues -> peca que o See-through conhece, e frase -> o que fazer."""
import re
class Falha(ValueError): pass
# a ordem importa: 'orelha de coelho' e enfeite da cabeca, 'orelha' e orelha
VOC = [('headwear', r'orelh(?:a|inha)s? de (?:coelh|gat|bich|raposa|lobo|cachorr)\w*|chap[ée]us?(?: ou enfeite)?|boinas?|bon[ée]s?|gorros?|capuz|cartola|tiaras?|coroas?|chifres?|presilhas?|la[çc]os? (?:de|do) cabelo|enfeites?(?: (?:de|do) cabelo| da cabeça)?|v[ée]u'),
    ('handwear', r'braços? e m[ãa]os?'), ('neckwear', r'golas?(?: ou laço)?|la[çc]os? do pescoço|gravatas?(?:-borboleta)?|colar(?:es)?|cachec[óo]l|gargantilhas?|len[çc]os?'),
    ('eyewhite', r'(?:parte )?(?:branc[oa]|clara)s? d(?:o|os|e) olhos?|clara do ovo|escler[ao]s?'), ('irides', r'[íi]ris|pupilas?'), ('eyelash', r'c[íi]lios?'), ('eyebrow', r'sobrancelhas?'),
    ('eyewear', r'[óo]culos|tapa-olhos?|visor(?:es)?|viseiras?'), ('earwear', r'brincos?(?: ou fone)?|fones?(?: de ouvido)?|headsets?'), ('ears', r'orelhas?'), ('eyes', r'olhos?'), ('nose', r'nariz'), ('mouth', r'bocas?|l[áa]bios?|dentes?|l[íi]ngua'), ('face', r'rostos?|caras?|bochechas?'),
    ('front hair', r'franjas?|cabelos? da frente|mechas? da frente'), ('back hair', r'cabelos? de tr[áa]s|rabos? de cavalo|marias?-chiquinhas?|tran[çc]as?|drills?|coques?'), ('hair', r'cabelos?'), ('neck', r'pesco[çc]o'),
    ('bottomwear', r'roupas? de baixo|quadril|quadris|cintura|saias?|shorts?|cal[çc]as?|calcinha|bermudas?'), ('topwear', r'roupas? de cima|collants?|mai[ôo]s?|blusas?|camisas?|camisetas?|jaquetas?|casacos?|vestidos?|corpo|tronco|peitos?|busto|seios?|barriga|uniformes?|coletes?'),
    ('handwear', r'antebra[çc]os?|bra[çc]os?|m[ãa]os?|mangas?|luvas?|dedos?'), ('footwear', r'p[ée]s?|botas?|sapatos?|t[êe]nis|saltos?|sand[áa]lias?'), ('legwear', r'pernas?|coxas?|canelas?|meias?(?:-calça)?|joelhos?'),
    ('tail', r'rabos?|rabinhos?|caudas?'), ('wings', r'asas?'), ('objects', r'objetos?|vassouras?|bolsas?|mochilas?|microfones?|armas?|espadas?|cajados?|livros?|guarda-chuvas?|flor(?:es)?')]
_R = re.compile(r'(?<![\wçãéíóáêô-])(?:' + '|'.join(f'(?P<k{i}>{r})' for i, (_, r) in enumerate(VOC)) + r')(?![\wçãéíóáêô])')
PAR = {'ears', 'eyewhite', 'irides', 'eyelash', 'eyebrow', 'eyes', 'handwear', 'legwear', 'footwear', 'earwear'}
def tag(nome):
    """Peca do See-through que corresponde ao nome, ou None."""
    m = _R.search(str(nome).lower()); return VOC[int(m.lastgroup[1:])][0] if m else None
def lado(t):
    """Esquerda e direita de quem olha a imagem."""
    t = str(t).lower(); e, d = bool(re.search(r'\besquerd[ao]s?\b', t)), bool(re.search(r'\bdireit[ao]s?\b(?! (o|a|os|as) )', t)); return 'ambos' if e and d else 'esquerda' if e else 'direita' if d else ''
FEM = r'(?:orelha|sobrancelha|perna|coxa|canela|meia|bota|sand|m[ãa]o|manga|luva|clara|[íi]ris|pupila|tran|asa)'
def com_lado(n, l): return f"{n} {l}" if re.match(FEM, n) else f"{n} {l[:-1]}o" if l else n
def partes(t):
    """Todas as pecas citadas, com o lado: 'quadril, perna esquerda e direita' -> [quadril, perna esquerda, perna direita]."""
    t = str(t).lower(); ms = list(_R.finditer(t)); r = []
    for i, m in enumerate(ms):
        resto = t[m.end():ms[i + 1].start() if i + 1 < len(ms) else len(t)]; resto = re.split(r'[.;\n]', resto)[0]; l = lado(resto); n = re.sub(r's\b', '', m[0]) if l and m[0] not in ('óculos', 'íris', 'iris', 'tênis') else m[0]
        for q in (('esquerda', 'direita') if l == 'ambos' else (l,)): r.append(com_lado(n, q) if q else n)
    return list(dict.fromkeys(r))
TIRA = r'\b(tir[ae]r?|remov[ae]r?|apag(?:a|ar|ue)|exclu[ia]r?|delet[ae]r?|excessos?|sobr(?:a|ou|ando)|limp(?:a|ar|e))\b'
FALTA = r'\b(falt(?:a|ou|am|aram|ando)|não (?:fez|gerou|criou|saiu|veio)|cri(?:a|ar|e)|ger(?:a|ar|e|ou)|adicion[ae]r?|coloc(?:a|ar)|p[õo]e|sumiu)\b'
SEPARA = r'\b(separ\w*|divid\w*|divis\w*|reparte|reparta|cort(?:a|ar|e) em|junt[ao]s?\b(?! com o fundo)|mescl\w*|grudad[ao]s?|colad[ao]s?|misturad[ao]s?)'
UNE = r'\b(une|unir|una|junt(?:a|ar|e) (?:a|as|o|os|ess[ae]s?|com|tud[oa])\b|mescl(?:a|ar|e) (?:a|as|o|os|ess[ae]s?|com)\b)'
def entende(texto, camadas=0, area=False):
    """[acao] pelas palavras. Lista vazia = nao deu pra saber. camadas = quantas estao selecionadas."""
    t = ' '.join(str(texto).split()); r = []
    for f in re.split(r'[.;\n]+(?:\s|$)|,? e tamb[ée]m |,? depois (?=\w)', t):
        b = f.lower().strip(' ,.!?')
        if not b: continue
        ps = partes(b); l = lado(b)
        m = re.search(r'\b(?:renomei[ae]r?|cham[ae](?:r)?|nome(?:ia)?)\b.*?\b(?:para|pra|de|como)\s+["“]?(.+?)["”]?$', b)
        if m and camadas == 1: r.append(dict(acao='renomear', nome=m[1])); continue
        if re.search(r'\b(refaz|refaça|redesenh\w*|muda|mude|troc\w+|alis\w+|corrig\w+|deix[ae]|pint[ae]r?)\b', b) and camadas and not (l == 'ambos' or re.search(r'\bseparad', b)): r.append(dict(acao='refazer', texto=f)); continue
        if re.search(UNE, b) and camadas > 1: r.append(dict(acao='unir')); continue
        if re.search(r'\b(complet\w*|escondid\w*|por baixo|continu\w+|por tr[áa]s)\b', b) and camadas and not re.search(SEPARA, b): r.append(dict(acao='completar', texto=f)); continue
        if re.search(TIRA, b): r.append(dict(acao='tirar', texto=f, partes=ps)); continue
        if re.search(FALTA, b) and ps and not re.search(r'\bfalt\w+ (?:separ|divid)', b): r += [dict(acao='faltou', parte=p) for p in ps]; continue
        if re.search(FALTA, b) and area: r.append(dict(acao='completar' if camadas else 'faltou', texto=f, parte=f)); continue
        so = {re.sub(r' (esquerd|direit)[ao]$', '', p) for p in ps}
        if (re.search(SEPARA, b) or l == 'ambos') and l == 'ambos' and len(so) <= 1 and (camadas or ps): r.append(dict(acao='lados', parte=next(iter(so), ''))); continue
        if re.search(SEPARA, b) and ps: r.append(dict(acao='separar', partes=ps)); continue
        if re.search(r'\b(é|são|eh|sao)\b', b) and len(ps) == 1 and (area or camadas): r.append(dict(acao='separar' if area else 'renomear', partes=ps, nome=ps[0])); continue
        m = re.search(r'\b(?:iss?[ot]o?|ess[ae]s?|est[ae]s?|aqui|a[íi]|parte|peça)\b.*?\b(?:é|são|eh|sao)\s+(?:só\s+)?(?:o|a|os|as|uma?|d[oa]s?)\s+([a-zà-ú][\wà-ú-]*(?: (?:d[aeo]s?|com) [\wà-ú-]+| [\wà-ú-]+)?)$', b)
        if m and not ps and (area or camadas == 1): r.append(dict(acao='separar' if area else 'renomear', partes=[m[1]], nome=m[1])); continue      # nome que nao esta no vocabulario (cinto, laco, bolso): vale como a pessoa escreveu
        if ps and re.fullmatch(r'[\wçãéíóáêô, -]+', b) and not camadas: r += [dict(acao='faltou', parte=p) for p in ps]; continue
        if len(ps) > 1: r.append(dict(acao='separar', partes=ps)); continue
        if camadas: r.append(dict(acao='refazer', texto=f)); continue
        return []
    # "essa parte e do quadril, separar a perna esquerda e direita" ja sai numa acao so; duas seguidas viram uma
    o = []
    for x in r:
        if o and x['acao'] == o[-1]['acao'] == 'separar': o[-1]['partes'] = list(dict.fromkeys(o[-1]['partes'] + x['partes']))
        else: o.append(x)
    return o
DIZ = dict(tirar='tirar o excesso', faltou='fazer o que faltou', lados='separar esquerda e direita', separar='separar em partes', refazer='refazer', completar='completar', unir='unir', renomear='dar outro nome')
def resumo(a): return DIZ[a['acao']] + (': ' + ', '.join(a['partes']) if a['acao'] == 'separar' else ': ' + a['parte'][:60] if a['acao'] in ('faltou', 'lados') and a.get('parte') else '')
