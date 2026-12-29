import collections
import csv
import json

from kirtis.morphology import MorphLexicon
from kirtis.phonology import normalize_kirtis as norm

lex = MorphLexicon()
tags = {t.lower(): ts for t, ts in map(json.loads, open('tags.jsonl'))}
diff = [
    r
    for r in csv.DictReader(open('google-94.csv', encoding='utf-8-sig'))
    if r['agreement'].startswith('different')
]
for n, r in enumerate(diff):
    t = r['context']
    i = int(r['idx'])
    w = r['form']
    a, b = map(norm, [r['heard'], r['google']])
    d = lex.lookup(w) or {}
    v = {norm(y['form'].lower()): y['sigs'] for y in d.get('variants', [])}
    p, f = tags[t][i][1:]
    print(
        n,
        a,
        b,
        r['target'],
        p,
        ' '.join(''.join(z.split('=')[1][:3] for z in f.split('|') if '=' in z) for _ in [0]),
        '/'.join(','.join(x[0] for x in v.get(m, [])[:2]) or '-' for m in (a, b)),
        t,
    )
# Explicit readings after inspecting each sentence. Blank where context or lexical evidence is inadequate.
notes = """-|Proper name with no matching entry
atsitū̃pė|Past tense, third person, one dictionary reading
atsitū̃pė|Plural subject still takes the same third-person past form
aũkštą|Ninth floor, accusative noun after į
aũkštą|Second floor, accusative noun after į
avẽlės|Sheep are the plural subject of ėda
dìdelės|Modifies dvi salos, feminine nominative plural
diẽnos|Visos marks nominative plural, subject of būtų
-|Single untyped entry, no reliable case evidence
gãli|Implied third-person subject of būti
-|Knapt galva allows an instrumental interpretation
-|No lexicon entry for plural agent noun
-|No lexicon entry for plural agent noun
gerà|Agrees with bičiulė, feminine nominative singular
girdì|Direct question to the fish, second person
ìlga|Su barzda requires instrumental singular
-|Passive participle modifying medžiai, dictionary only has infinitive
kãtės|Cats are plural agents of ės
kitàs|Agrees with problemas, feminine accusative plural
kitõs|Po kitos takes genitive singular in viena po kitos
-|No matching form for the genitive noun
kokiõs|Iš planetos requires genitive singular
kokiõs|Agrees with apgaulės in genitive singular
-|Personal name lacks a reliable entry
-|Expressive animal sound, single interjection entry
-|Quoted animal sound, single interjection entry
míela|Impersonal predicate bus miela
~morkóms|Dative plural, single attestation
murzinà|Mergelė is feminine nominative singular
niekùs|Accusative plural object of tauzysi
-|Passive participle modifying rąstai, dictionary only has infinitive
-|Proper name in a mathematical term
órus|Weather noun after pagal, accusative plural
-|Passive participle modifying siūlai, dictionary only has infinitive
pàčios|Agrees with nominative plural knygos
pìrmosios|Agrees with nominative plural atostogos
-|Vocative, no reliable entry
-|Vocative, no reliable entry
plẽkšnė|Fish as nominative subject of atplaukė
-|Surname, no matching entry
~septýnetą|Accusative singular object, single attestation
skirtà|Feminine passive participle agreeing with bausmė
skrýbėlę|Accusative singular object of kilstelėdamas
skrýbėlę|Accusative singular after per
-|Carpenter is the singular subject, no typed entry
sūnùs|Curated nominative singular subject
sū́nus|Curated accusative plural object after abu
-|No typed entry for the feminine subject
trečià|Feminine nominative agreeing with zvonkė
turì|Imperative žaisk establishes second person in the condition
-|Untyped isolated entry
-|Untyped isolated entry
-|Surname rather than the month name
víena|Su gėle requires instrumental singular
vìlniuje|Place name, locative singular
vìsas|Masculine singular subject miestelis
visõs|Genitive singular modifying produkcijos
šiaulių̃|Place name after iš, genitive plural
žõlės|Nominative plural coordinated with piktžolės""".splitlines()
assert len(notes) == len(diff) == 59
for r, note in zip(diff, notes, strict=False):
    mark, why = note.split('|')
    value = mark.lstrip('~')
    entry = lex.lookup(r['form']) or {}
    choices = {norm(v['form'].lower()): v for v in entry.get('variants', [])}
    if value != '-':
        assert norm(value) in choices, (value, choices)
    decision = (
        'review'
        if mark.startswith('~') or mark == '-'
        else 'ours'
        if norm(r['heard']) == norm(value)
        else 'google'
        if norm(r['google']) == norm(value)
        else 'neither'
    )
    r.update(
        kirtis=value,
        reason_context=why,
        decision=decision,
        lexicon=' / '.join(choices),
        attestations=choices.get(norm(value), {}).get('count', ''),
    )

print(collections.Counter(r['decision'] for r in diff))
print(
    [
        (r['kirtis'], r['attestations'])
        for r in diff
        if r['decision'] != 'review' and r['attestations'] < 3
    ]
)
with open('correction/review.csv', 'w', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=diff[0])
    w.writeheader()
    w.writerows(diff)
