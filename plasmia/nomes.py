"""Nomes mais especificos pras camadas, a partir das etiquetas de anime da imagem e de cada peca."""
import re
T = {  # nome que o recorte da -> (etiqueta, nome em portugues); ganha a etiqueta mais forte
    'chapéu ou enfeite': [('beret', 'boina'), ('witch hat', 'chapéu de bruxa'), ('baseball cap', 'boné'), ('mini hat', 'chapeuzinho'), ('top hat', 'cartola'), ('straw hat', 'chapéu de palha'), ('santa hat', 'gorro de Natal'), ('beanie', 'gorro'), ('hat', 'chapéu'), ('tiara', 'tiara'), ('crown', 'coroa'), ('maid headdress', 'touca de maid'), ('hairband', 'arco de cabelo'), ('hair bow', 'laço de cabelo'), ('hair ribbon', 'fita de cabelo'), ('hair flower', 'flor de cabelo'), ('carrot', 'enfeite de cenoura'), ('hairclip', 'presilha'), ('goggles on head', 'óculos na cabeça'), ('headphones', 'fone'), ('headset', 'fone com microfone'), ('veil', 'véu'), ('halo', 'halo'), ('animal ears', 'orelhas de bicho'), ('horns', 'chifres'), ('head wings', 'asinhas da cabeça'), ('hood', 'capuz'), ('hair ornament', 'enfeite de cabelo')],
    'gola ou laço': [('necktie', 'gravata'), ('bowtie', 'gravata-borboleta'), ('scarf', 'cachecol'), ('choker', 'gargantilha'), ('neck ribbon', 'fita do pescoço'), ('necklace', 'colar'), ('sailor collar', 'gola de marinheiro'), ('neckerchief', 'lenço'), ('detached collar', 'gola'), ('collar', 'gola'), ('bow', 'laço'), ('brooch', 'broche')],
    'brinco ou fone': [('headphones', 'fone'), ('headset', 'fone com microfone'), ('earrings', 'brinco'), ('earphones', 'fone de ouvido')],
    'óculos': [('goggles', 'óculos de proteção'), ('sunglasses', 'óculos escuros'), ('glasses', 'óculos'), ('eyepatch', 'tapa-olho'), ('blindfold', 'venda'), ('covered eyes', 'venda')],
    'roupa de cima': [('dress', 'vestido'), ('jacket', 'jaqueta'), ('coat', 'casaco'), ('hoodie', 'moletom'), ('vest', 'colete'), ('sweater', 'suéter'), ('kimono', 'quimono'), ('school uniform', 'uniforme'), ('crop top', 'top'), ('t-shirt', 'camiseta'), ('shirt', 'camisa'), ('leotard', 'collant'), ('swimsuit', 'maiô'), ('armor', 'armadura')],
    'roupa de baixo': [('pleated skirt', 'saia de pregas'), ('skirt', 'saia'), ('shorts', 'short'), ('pants', 'calça'), ('dress', 'saia do vestido'), ('hakama', 'hakama')],
    'perna': [('thighhighs', 'meia alta'), ('pantyhose', 'meia-calça'), ('kneehighs', 'meia até o joelho'), ('socks', 'meia'), ('bare legs', 'perna'), ('barefoot', 'perna')],
    'pé': [('barefoot', 'pé'), ('thigh boots', 'bota longa'), ('boots', 'bota'), ('high heels', 'salto'), ('sneakers', 'tênis'), ('sandals', 'sandália'), ('loafers', 'sapato'), ('shoes', 'sapato')],
    'braço e mão': [('gloves', 'braço com luva'), ('detached sleeves', 'braço com manga solta'), ('long sleeves', 'braço com manga'), ('wide sleeves', 'braço com manga larga'), ('short sleeves', 'braço'), ('sleeveless', 'braço'), ('bare arms', 'braço')],
    'objeto': [('microphone', 'microfone'), ('lollipop', 'pirulito'), ('candy', 'doce'), ('sword', 'espada'), ('katana', 'katana'), ('staff', 'cajado'), ('wand', 'varinha'), ('gun', 'arma'), ('book', 'livro'), ('umbrella', 'guarda-chuva'), ('phone', 'celular'), ('pumpkin', 'abóbora'), ("jack-o'-lantern", 'abóbora'), ('ghost', 'fantasma'), ('teruterubouzu', 'boneco'), ('flower', 'flor'), ('bouquet', 'buquê'), ('cup', 'copo'), ('food', 'comida'), ('guitar', 'guitarra'), ('bag', 'bolsa'), ('handbag', 'bolsa'), ('shoulder bag', 'bolsa'), ('backpack', 'mochila'), ('stuffed toy', 'pelúcia'), ('butterfly', 'borboleta'), ('fan', 'leque'), ('broom', 'vassoura'), ('leek', 'cebolinha'), ('skull', 'caveira'), ('pouch', 'bolsinha')],
}
SOLTO = [x for k in ('objeto', 'chapéu ou enfeite', 'gola ou laço') for x in T[k]] + [('wings', 'asa'), ('feathers', 'pena'), ('star (symbol)', 'estrela'), ('heart', 'coração'), ('belt', 'cinto'), ('hand', 'mão'), ('ribbon', 'fita'), ('petals', 'pétala'), ('chain', 'corrente'), ('tail', 'rabo')]
CABELO = [('twin drills', 'drill'), ('drill hair', 'drill'), ('twintails', 'maria-chiquinha'), ('low twintails', 'maria-chiquinha'), ('twin braids', 'trança'), ('hair rings', 'argola de cabelo'), ('double bun', 'coque')]
PENTEADO = [('twin drills', 'drill'), ('drill hair', 'drill'), ('low twintails', 'maria-chiquinha'), ('twintails', 'maria-chiquinha'), ('side ponytail', 'rabo de cavalo'), ('high ponytail', 'rabo de cavalo'), ('ponytail', 'rabo de cavalo'), ('twin braids', 'trança'), ('single braid', 'trança'), ('side braid', 'trança'), ('braid', 'trança'), ('double bun', 'coque'), ('hair bun', 'coque'), ('single hair bun', 'coque'), ('hair rings', 'argola de cabelo')]
def base(n): return re.sub(r'( (esquerd[ao]|direit[ao]))?( \d+)?( mecha \d+)?$', '', n)
def escolhe(tab, geral, peca=None, corte=.35):
    b = max(((.55 * geral.get(t, 0) + .45 * peca.get(t, 0) if peca is not None else geral.get(t, 0), -i, p) for i, (t, p) in enumerate(tab)), default=(0, 0, '')); return b[2] if b[0] >= corte else ''
def melhora(nome, geral, peca=None):
    """geral = etiquetas da imagem; peca = etiquetas da camada sozinha."""
    b = base(nome); resto = nome[len(b):]
    if b in T: n = escolhe([(t, p) for t, p in T[b] if peca is None or peca.get(t, 0) >= .1 or peca.get(t.replace(' on head', ''), 0) >= .1], geral, peca, .35 if peca is None else .3); return n + resto if n else nome      # a peca sozinha tambem tem que parecer com o nome
    if peca and peca.get('teruterubouzu', 0) > .6: peca = dict(peca, ghost=max(peca.get('ghost', 0), peca['teruterubouzu']))      # sozinho, o fantasminha parece boneco de chuva
    if b == 'pedaço solto' and peca: n = escolhe([(t, p) for t, p in SOLTO if peca.get(t, 0) > .45 and ((t, p) not in T['objeto'] or geral.get(t, 0) >= .12) or (peca.get(t, 0) > .15 and geral.get(t, 0) > .5)], geral, peca, .35); return n if n else nome
    if b == 'cabelo de trás' and re.match(r' (esquerda|direita)', resto): n = escolhe(CABELO, geral); return n + resto if n else nome
    return nome
def sem_repetir(ns):
    """Dois nomes iguais ganham numero."""
    t = {n: ns.count(n) for n in ns}; k = {}; out = []
    for n in ns:
        if t[n] > 1: k[n] = k.get(n, 0) + 1; out.append(f'{n} {k[n]}')
        else: out.append(n)
    return out
