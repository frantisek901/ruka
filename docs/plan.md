<!-- Zdroj: /home/frk/.posit/assistant/plans/2026-11-28-1933-plan.md
     Tento soubor je pracovní plán projektu, udržovaný v gitu.
     Při změně rozhodnutí aktualizuj oba soubory. -->

## Stav k 29. 11. 2026

Tento plán byl schválen na začátku a od té doby se části odchýlily. Nemazal
jsem původní text — je užitečné vidět, co se plánovalo a co z toho vzniklo.

**Hotovo:** M0, M1, M2, M3, M4, M5, M6, M7. 231 testů, 22 commitů.

**Odchylky od plánu, s důvodem:**

| plán | realita | proč |
|---|---|---|
| numba pro horkou smyčku | všechno v numpy | L0 je 4 ms/kapku, L1 26 ms, numba by nepřinesla dost |
| chlupy se ohýbají a slepují | chlup je pevná překážka se směrovou cenou | ohyb je v L0 nekonzistentní s energií kroku; patří do L1, kde na něj není rozpočet |
| L2 jako lubrikační model | L2 jako tlakový potenciál s kontaktní linií | lubrikace pro 3mm kapku predikuje metry za sekundu, tedy mimo platnost modelu |
| `web/editor.html` + `server.py` | `src/ruka/web/server.py` se stránkou v sobě | jeden soubor, žádný framework, méně kódu |
| ruční obtahování chlupů | jen automatika (structure tensor) | na skutečné fotce se to ještě nezkoušelo; obtahování nemá smysl psát dřív |
| extrakce trajektorie z videa | tracker hotový, reálné video chybí | čeká na Františka a Fráňu |

**Co zůstalo nedodělané a je to správně:** nic z toho, co je hotové, není
provizorní. Co není hotové, je pojmenované: reálná kalibrace, ověření L1 na víc
svazích, ruční obtahování.

---

# Projekt `ruka` — plán

Simulace toku kapky vody po hřbetu ruky od zápěstí ke konečkům prstů, s chlupy
jako hlavním mechanismem, který cestu usměrňuje. Inspirace: Malcolmova scéna
v Jurském parku — deterministický systém, jehož výsledek nelze uhodnout, protože
ho určují detaily počátečních podmínek.

Cíl formulovaný jako otázka: *když kápnu sem, kudy poteče — a jak moc to závisí
na tom, kam kápnu, jak velkou kapku dám a jak vypadá pattern chlupů?*

Projekt dělám s Fráňou (syn). Tomu odpovídá i nárok na čitelnost kódu: každý
modul musí být vysvětlitelný nahlas, ne jen funkční.

---

## 1. Rozhodnutí, na kterých plán stojí

| Otázka | Volba | Důsledek |
|---|---|---|
| Příchod kapky | položená na povrch, bez dopadu | žádný rozstřik, kvazistatický tok |
| Chlupy | tuhé překážky s orientací **+** ohýbání a slepování | chlup je stavová veličina (úhel, mokrost), ne jen překážka |
| Jádro simulace | Python + numpy (numba pro horkou smyčku) | ověřeno: kola pro Python 3.14 existují (numpy 2.5.5, scipy 1.18, numba 0.68) |
| Význam „1000×“ | obojí: 1000 replik z téhož bodu **i** mřížka startů | dva výstupy: rozptyl cest a mapa povodí |
| Editor ruky | YAML jako zdroj pravdy + webový náhled s posuvníky | LLM edituje YAML, diff v gitu je čitelný, web jen renderuje |
| Chlupy z fotky | automatická extrakce + ruční obtahování jako záloha | fotka z mobilu s pravítkem, směrové pole přes structure tensor |
| Reálný pokus | ano, kalibrační trať | video shora → trajektorie → porovnání se simulací |
| První dodávka | fáze 1 (fyzika) + abstraktní ruka s heatmapou | běžící kód, na kterém stavíme zbytek |

Analýza a grafy: R (tidyverse, ggplot2 4.0.3, Quarto 1.10.19 — vše v systému).
Simulace: Python. Rozhraní mezi nimi je **tabulka výsledků**, ne volání kódu.

---

## 2. Fyzika, kterou budeme modelovat (obsah `docs/fyzika.md`)

### 2.1 Geometrie a gravitace
Ruka jako výškové pole $Z(x,y)$ nad rovinou stolu, definované na masce (půdorys
ruky). Kapka se sbírá v údolích: mezi šlachami na hřbetu, v meziprstních kanálech,
v prohlubni dlaně. Na konvexních hranách (bok prstu, kloub) kontaktní linie
uvízne a kapka **přeteče až po překonání kapilární bariéry** — vzniká diskrétní
skok, nikoli plynulý pohyb. Toto je první zdroj „rozhodování“ kapky.
Náklon a rotace ruky = gravitační vektor v souřadnicích ruky; volitelně vibrace.

### 2.2 Kapka a smáčení
Kapilární délka vody $\ell_c=\sqrt{\gamma/\rho g}\approx 2{,}7$ mm. Pod ní se
kapka chová jako koule, nad ní se placatí. Kontaktní úhel na kůži ~60–90°,
rozhodující je hystereze $\Delta\cos\theta=\cos\theta_r-\cos\theta_a$ (typicky
0,3–0,5). Retenční síla kontaktní linie:

$$F_{ret}\approx\gamma\, w\,\bigl(\cos\theta_r-\cos\theta_a\bigr)$$

kde $w$ je šířka kontaktní linie kolmo ke směru pohybu. Síla hmotnosti roste
jako $R^3$, retence jako $R$ — proto malé kapky drží a velké jedou. Kritérium
skluzu (Furmidge) je

$$\rho V g \sin\alpha = \gamma\, w\, \bigl(\cos\theta_r-\cos\theta_a\bigr)$$

Není to univerzální konstanta: závisí na tvaru kapky, tedy na kontaktním úhlu.
Pro kapku zhruba polokulovou ($\theta\approx 90°$, $V=\tfrac{2}{3}\pi R^3$,
$w=2R$) a $\Delta\cos\theta=0{,}5$ vychází $R_{krit}\approx 1{,}9\,\text{mm}
\big/\sqrt{\sin\alpha}$ — tedy ~1,9 mm na svislé stěně a ~3,7 mm při sklonu 15°.
Pro lépe smáčející povrch ($\theta\approx 60°$, plošší kapka) se to posune
k ~6 mm při 15°. **Rozptyl mezi 2 a 6 mm je důsledek modelu tvaru kapky, ne
nejistota měření**, a proto ho ve fyzice uvedu i s odvozením. Praktický důsledek
pro experiment: velikosti kapek $R$ = 1; 2; 3; 5 mm (objem položené kapky
$\tfrac{2}{3}\pi R^3$ ≈ 2; 17; 57; 262 µL), aby jedna ležela pod prahem a
poslední výrazně nad ním. Pozor: chlupy tento práh
zvyšují (pinning na překážkách), ne snižují — takže reálná hranice bude výš než
hladký povrch a to je samo o sobě testovatelná předpověď.

### 2.3 Pohyb kapky
Režimy: pinning → stick-slip → plynulé klouzání → odkapávání ocásku (pearling).
Nestabilita zadní kontaktní linie vede k *fingering*: kapka se v bifurkačním bodě
rozhoduje mezi dvěma směry. Přechodové kritérium pro odtržení ocásku a pro
bifurkaci. Tady vzniká path dependency, kterou chceme měřit, ne obcházet.

### 2.4 Chlupy
Tři režimy podle poměru velikostí:
- $d_{hair}\ll R$ → chlup je pin a lokální topografie,
- $d_{hair}\sim R$ → přepážka, kapka musí obejít nebo přelít,
- $d_{hair}\gg R$ → kapka teče **po** chlupu snáz než přes něj; chlup je vodič.

Orientace chlupů tvoří vektorové pole, z něhož vzniká anizotropní vodivost
povrchu — hlavní mechanismus, kterým pattern chlupů určuje směr. Mechanika:
- ohyb chlupu jako vetknutý nosník, $F_{bend}=3EI\,\delta/L^3$; kapka ohne chlup,
  až když její tah překoná prahovou sílu → chlup se ohne a *přitom posune kapku*,
- meniskus mezi dvěma mokrými chlupy je přitahuje (elastokapilarita, clumping),
  čímž vznikne kanál, který vede další vodu,
- chlup se po průchodu kapky nevrátí do původní polohy okamžitě.

Hustota lidských chlupů na hřbetu ruky: řádově 10–40 na cm², délka 5–15 mm,
průměr 0,06–0,12 mm. **Průměr chlupu je hluboko pod rozlišením výškové mřížky**
(0,25 mm), proto chlupy nikdy nejsou součástí $Z(x,y)$ — jsou to vektorové
objekty působící silami na kontaktní linii. To je klíčové architektonické
rozhodnutí, ne detail.

### 2.5 Prostředí a stochastika
Šum kontaktního úhlu, heterogenita pokožky, náhodné rozmístění chlupů, volitelně
odpařování. Systém ten šum amplifikuje — proto 1000 běhů nedá 1000 stejných cest.

### 2.6 Vědomě vynecháno
Rozstřik při dopadu, vnitřní proudění v kapce, odpařování jako hlavní efekt,
biologie růstu chlupů, vliv potu a mazu na smáčení (jen jako konstantní posun
kontaktního úhlu).

---

## 3. Tři úrovně modelu

| Úroveň | Co to je | K čemu | Náklad |
|---|---|---|---|
| **L0** | anizotropní náhodná procházka po výškovém poli s cenovou funkcí (sklon + chlupy + šum) | tisíce běhů, mapa povodí, mapa nepředvídatelnosti | vteřiny |
| **L1** | lagrangiánská kapka s konečnou kontaktní plochou, silová bilance pinning/překážka/ohyb | hlavní model, fyzikálně obhajitelný | minuty na experiment |
| **L2** | tenkovrstvý lubrikační model | referenční ověření **jen na hladkém povrchu bez chlupů** | hodiny, až M7 |

L0 a L1 sdílí stejnou geometrii, stejné pole chlupů a stejný výstupní formát,
takže výsledky jdou porovnat. L2 slouží k tomu, abychom věděli, jak velkou chybu
dělá L1 na tom nejjednodušším případě.

---

## 4. Architektura repa

```
ruka/
  README.md
  AGENTS.md                  projektová paměť (rozhodnutí, konvence)
  pyproject.toml             balíček ruka, závislosti
  .gitignore  .gitattributes .githooks/pre-commit
  docs/
    fyzika.md                ← dodávka M0
    rozhodnuti.md            log rozhodnutí s odůvodněním (ADR)
    provoz.md                jak co spustit
  hands/
    abstract_v1.yaml         ← dodávka M0
  src/ruka/
    geometry/  spec.py build.py grid.py export.py     # YAML → výškové pole
    hair/      field.py patterns.py extract.py        # pole chlupů, fotka
    flow/      drop.py physics.py integrator.py sim.py
    experiment/ design.py run.py metrics.py store.py
    viz/       heatmap.py paths.py basins.py
    cli.py
  web/
    editor.html              YAML + posuvníky + live náhled (M4)
    server.py                jediný zdroj pravdy: volá tentýž builder
  tests/
  out/                       rendery, výsledky — mimo git
```

Data a fotky: `data/` je symlink mimo git (jako v ostatních projektech),
fotky mobilu do `~/data/ruka/photos/`. Výsledky experimentů do
`out/results/<exp_id>/` s manifestem obsahujícím hash YAML specu a `git rev-parse`
— aby každý obrázek šel dohledat.

### Formát specu ruky
YAML, verzovaný (`schema: ruka/hand@1`), vše v milimetrech, žádné magické
konstanty v kódu. Zjednodušený náčrt:

```yaml
schema: ruka/hand@1
name: abstract_v1
domain: {x: [-20, 130], y: [-60, 60], resolution: 0.25}
orientation: {tilt_deg: 15, roll_deg: -8}
anatomy:
  wrist:   {center: [0, 0], width: 55, height: 14, profile: cylinder}
  palm:    {outline: [[-5,-28],[60,-30],[85,-22],[88,22],[58,30],[-5,26]],
            dome_amp: 9, dome_shape: 2.4,
            grooves: [{axis: x, at_y: [-15,-5,5,15], depth: 1.2, width: 4}]}
  knuckles:[{at: [82,-21], r: 8, bump: 3.5}, ...]
  fingers: [{root: [88,-24], tip: [145,-30], r: 9, taper: 0.85}, ...]
  thumb:   {root: [55, 26], tip: [95, 55], r: 11}
  nails:   [{finger: 0, from: 0.75}]      # plošší, bez chlupů
hairs: null                               # doplní M1
```

Builder: půdorys jako 2D SDF (obočí dlaň + prsty + palec) → maska; výška jako
funkce vzdálenosti od hrany (oblouk) + aditivní hřebeny/žlábky/klouby; náklon
jako rotace gravitačního vektoru, ne geometrie (aby půdorys zůstal čitelný
a mřížka pravoúhlá). Důsledek: `Z` je analytická a hladká, rozlišení je jen
parametr rasterizace a obecný tvar ruky se ladí čísly v YAML.

---

## 5. První dodávka (M0) — co přesně vznikne

**1. `docs/fyzika.md`** — rozbor z oddílu 2 v plném rozsahu: režimy, rovnice,
tabulka parametrů s hodnotami a zdroji, odvození crossoveru velikosti kapky,
seznam zanedbaných jevů. Pro tebe a Fráňu, česky.

**2. `docs/rozhodnuti.md`** — osm rozhodnutí z tabulky 1 s odůvodněním a s tím,
co by se změnilo, kdybychom je změnili.

**3. Skelet repa** — `pyproject.toml`, `.venv`, závislosti (numpy, matplotlib;
scipy volitelně), `.gitignore` / `.gitattributes` / pre-commit hook proti
velkým souborům, `README.md`, `AGENTS.md`.

**4. `src/ruka/geometry/`** — `spec.py` (načtení + validace YAML, chybové
hlášky rozumějící člověku), `build.py` (SDF → výškové pole), `grid.py`
(rasterizace, maska, gradienty), `export.py` (npz + JSON manifest s hashem).

**5. `hands/abstract_v1.yaml`** — abstraktní ruka, zápěstí → 4 prsty + palec,
sklon 15°, meziprstní kanály, šlachy. Cíl: z půdorysu a heatmapy je na první
pohled poznat ruka.

**6. Vizualizace** — `ruka render hands/abstract_v1.yaml`:
(a) heatmapa $Z$ s vrstveným stínováním a vrstevnicemi, půdorys ruky,
(b) řez kolmo na osu ruky (profil prstu a meziprstní kanál),
(c) 3D drátěný model pro kontrolu, že to není jen placatá skvrna.

**7. `tests/`** — maska pokrývá očekávanou plochu ±2 %; $Z$ v rozumném rozsahu;
podélný profil klesá od zápěstí k prstům; build je deterministický (hash stejný
při dvou spuštěních); chybný YAML dá srozumitelnou chybu, ne traceback.

**Instalace do `.venv`.** Projektová konvence je neinstalovat bez dotazu, takže
to říkám předem: M0 potřebuje `numpy` a `matplotlib` (pytest jako testovací
nástroj), nic víc. `scipy` a `numba` přijdou až v M3, `opencv`/`scikit-image`
v M5 — a vždy se zeptám předem.

**Kritérium hotovo:** z čistého klonu `pip install -e . && ruka render
hands/abstract_v1.yaml` vyrobí tři obrázky a `pytest` projde. Nic z toho
nezůstane netestované.

---

## 6. Další milníky

| # | Obsah | Výstup | Náklad |
|---|---|---|---|
| M1 | pole chlupů: `hair/field.py` (pozice, směr, délka, průměr, tuhost), generátory patternů (Poisson, mřížka, radiální, vír, „peří“), syntetické patterny v YAML | heatmapa s překryvem chlupů, vektorové pole směru | M |
| M2 | L0 tok + experiment runner: mřížka startů, 1000 replik, metriky cesty (délka, tortuozita, koncová oblast, důvod konce), ukládání | mapa povodí (barva = kam dojede), mapa nepředvídatelnosti (entropie konců v pixelu), překryv 1000 cest | L |
| M3 | L1 kapka: pinning, hystereze, přelévání hran, ohyb a slepování chlupů, numba | fyzikální model + porovnání L0 vs L1 na stejné ruce | L |
| M4 | webový editor: YAML + posuvníky, live náhled, uložení zpět | `python -m ruka.serve` → stránka v Positron Vieweru | M |
| M5 | fotka → patterny: oprava perspektivy podle pravítka, structure tensor, ruční obtahování v ROI, náhled k porovnání okem | `hair/extract.py` + uložený pattern jako YAML | L |
| M6 | kalibrační trať: protokol (injekční stříkačka, stativ, telefon shora), extrakce trajektorie z videa, porovnání se simulací | `docs/kalibrace.md` + skript na trajektorii | L |
| M7 | L2 referenční model na hladkém povrchu + Quarto report celého projektu | článek pro Fráňu | XL |

Pořadí M1 → M2 držím, protože L0 na reálném poli chlupů odpovídá na hlavní
otázku projektu dřív a levněji než L1.

---

## 7. Rizika a meze

- **L1 není Navier–Stokes.** Je to fenomenologická silová bilance. Musí to být
  v dokumentaci řečeno nahlas, jinak si budeme myslet, že modelujeme víc, než
  modelujeme.
- **Mokrá vs. suchá ruka.** Výchozí nastavení: každá kapka startuje na suché
  ruce (chlupy se vrátí do původní polohy). Kumulativní smáčení za 1000 běhů je
  zajímavý jev, ale je to samostatný přepínač, ne default — jinak se výsledky
  nedají srovnávat mezi sebou.
- **Numba na Pythonu 3.14** je čerstvá; pokud se rozbije, L1 pojede vektorovaně
  přes numpy (všechny kapky najednou), jen pomaleji. Architektura s tím počítá.
- **Extrakce chlupů z fotky** je nejrizikovější část. Chlupy jsou tenké, málo
  kontrastní a kůže má vlastní texturu. Čekám částečný úspěch; proto ruční
  obtahování jako rovnocenná cesta, ne jako záchranná brzda.
- **Kalibrace bude hrubá.** Video z mobilu dá trajektorii s chybou řádu
  milimetru; na ověření řádových předpovědí („poteče doleva“, „zasekne se
  v meziprstí“) to stačí, na ověření rovnic ne.

---

## 8. Otázky, které nechávám otevřené do M1/M2

1. Má být ruka symetrická (zjednodušení pro pochopení) nebo hned asymetrická
   s palcem a různými délkami prstů? *Návrh: abstraktní verze asymetrická, ale
   s krátkým palcem — symetrie by zakryla zajímavé chování.*
2. Mají chlupy na prstech jinou orientaci než na hřbetu (na prstech míří
   konečky dolů, na hřbetu k zápěstí)? *Návrh: ano, a je to parametr — je to
   přesně ten pattern, který chceme zkoumat.*
3. Kde končí simulace: na konečku prstu, na okraji dlaně, v zápěstí, nebo
   „uvíznutím“? *Návrh: všechny čtyři konce jako kategorie s vlastní barvou
   v mapě povodí.*
