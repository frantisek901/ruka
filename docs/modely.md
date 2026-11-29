# Tři úrovně modelu a jak se liší

Projekt má tři úrovně, každá v samostatném modulu, každá s vlastním rozhraním,
které je ale zaměnitelné. To je celý smysl: `ruka compare` pustí na stejné
starty stejné ruky dva nebo tři modely a ukáže, **kde se rozcházejí**.

| | modul | co je kapka | hnací síla | náklad |
|---|---|---|---|---|
| **L0** | `flow/l0.py` | bod | vážený sklon + šum, parametr $\beta$ | 4 ms/kapku |
| **L1** | `flow/l1.py` | tuhé těleso s kontaktní plochou | silová bilance, fyzikální konstanty | 26 ms/kapku |
| **L2** | `flow/l2.py` | pole tloušťky | tlakový potenciál + kontaktní linie | 2800 ms/kapku |

Doba je naměřená na mřížce 0,5 mm (331 × 431 bodů) pro kapku startující na
prstu realistické ruky, 100–200 kroků. L2 je o dva řády dražší než L1 a to je
důvod, proč se používá jen na srovnání, ne na dávky.

---

## L0: náhodná procházka se směrovou cenou

Kapka je bod. V každém kroku zvažuje osm sousedů a vybírá váženě podle

$$p_i\propto\exp\!\bigl[-\beta(\Delta h_i + g_i + c_i)\bigr]$$

kde $\Delta h$ je stoupání, $g$ složka gravitace ve směru kroku a $c$ cena za
přejetí chlupu napříč. $\beta$ je volný parametr: velké $\beta$ = kapka sleduje
spád, malé = rozlévá se.

**Co umí:** tisíce běhů, mapy povodí, rozptyl. **Co neumí:** říct, jestli se
kapka vůbec pohne. $\beta$ to jen předstírá prahem `stick_threshold`.

### Délka cesty v L0 nekonverguje s mřížkou

Změřeno na realistické rukce, stejné starty, stejné $\beta$, jen jiné rozlišení:

| rozlišení | medián délky | medián kroků | délka/krok |
|---|---|---|---|
| 0,50 mm | 158 mm | 273 | 0,577 mm |
| 0,25 mm | 276 mm | 966 | 0,289 mm |

Délka kroku škáluje správně s mřížkou (0,577 ≈ 0,289 × 2), ale **počet kroků
roste rychleji než dvojnásobně** (273 → 966). Náhodná procházka na jemnější
mřížce prostě udělá víc odboček, takže celková dráha je delší.

**Důsledek:** čísla typu „medián délky cesty" z L0 nemají fyzikální význam a
nesmí se mezi rozlišeními srovnávat. Srovnávat jde jen **rozdělení konců**, a to
je naštěstí robustní: při 0,5 a 0,25 mm vyšlo 367 vs 370 kapek, které utečou
bokem prstu. Rozlišení tedy mění trajektorii, ale ne osud — a to je přesně
rozdíl, který je v projektu zajímavý.

Tohle je vlastnost metody, ne chyba, kterou lze opravit. Opravit by to šlo
jinak: krok by musel být fyzikální vzdálenost (daná velikostí kapky), ne pixel.
To je změna, která patří do L1, kde je krok odvozený z rychlosti, ne z mřížky.

---

## L1: silová bilance

Kapka má poloměr $R$, kontaktní plochu a dvě protichůdné síly:

- **váha po sklonu** $\rho V g \sin\alpha$, kde $\alpha$ je celkový sklon (tvar
  ruky **plus** její natočení, vektorově),
- **retence kontaktní linie** $\gamma w \Delta\cos\theta$.

Pohne se, jen když váha převýší retenci. Poměr roste jako $R^2$ (váha $\sim R^3$,
retence $\sim R$), takže mezi 2 a 2,5 mm je crossover:

| $R$ | váha | retence | kritický sklon |
|---|---|---|---|
| 2,0 mm | 0,102 mN | 0,175 mN | nikdy |
| 2,5 mm | 0,199 mN | 0,218 mN | nikdy |
| 3,0 mm | 0,343 mN | 0,262 mN | 50° |
| 4,0 mm | 0,814 mN | 0,350 mN | 25° |
| 6,0 mm | 2,748 mN | 0,524 mN | 11° |

Retence je $\gamma\,\pi a\,\Delta\cos\theta$ s $a = R\sin\theta$
a $\theta = 75°$; odvození v `flow/capillary.py`. Dřívější verze této
tabulky měla retenci bez faktoru $\pi$, tedy o třetinu nižší, a crossover
o půl milimetru jinde.

Navíc kapilární tah do žlábků (podle gradientu křivosti) a odpor chlupů.

**Co umí:** říct, že malá kapka stojí a velká jede, a kde přesně. **Co neumí:**
deformaci kapky, ocásek, rozpad.

---

## L2: tlakový potenciál

Kapka je pole tloušťky $h(x,y)$. Tlak na jejím dně

$$\Pi=\rho g\bigl(z_s - x\sin\alpha\bigr)-\rho g h-\gamma\kappa$$

a kapalina teče po spádu $\nabla\Pi$. Kontaktní linie se posouvá jako celek, když
tlakový rozdíl přes ni převýší hysterezi.

**Proč ne klasická lubrikace:** byla vyzkoušena a zavržena. Pro 3mm kapku
predikuje metry za sekundu, což je řádově mimo platnost tenkovrstvé aproximace.
Radši pomalejší poctivý model než rychlá špatná odpověď.

**Co umí:** zachovat tvar kapky a její objem. **Co neumí:** chlupy — vyhodí
`NotImplementedError`, protože chlup je liniová síla a tenhle model linie nemá.

---

## Jak je číst

**Čísla z L0 nejsou fyzikální výsledek.** Jsou to čísla modelu s parametrem,
který jsem zvolil, aby tok vypadal jako voda. Mají cenu potud, že ukazují, že
aparát funguje a že rozdíly mezi starty jsou velké.

**L1 je fyzikálně obhajitelný do té míry, do jaké jsou obhajitelné konstanty.**
$\gamma$, $\rho$, $g$ jsou skutečné; hystereze 0,4 a kontaktní úhel 75° jsou
odhady z literatury pro kůži. Model neřeší kontaktní linii, nahrazuje ji šířkou
a hysterezí.

**L2 slouží jako reference na jednoduchém případě** — hladký svah, žádné chlupy.
Když se L1 a L2 rozejdou na hladkém svahu, chyba je v L1. Když se rozejdou na
chlupaté ruce, může to být chlupy, které L2 neumí.

---

## Srovnání

```bash
# dva modely, 10 kapek z jednoho místa
ruka compare hands/realistic_v1.yaml --models L0 L1 -n 10

# všechny tři, 8 startů
ruka compare hands/realistic_v1.yaml --models L0 L1 L2 -n 4
```

Výstup: `summary.json` s tím, kolik kapek skončilo jak, a pro každou dvojici
modelů **shodu oblastí** (uteče kapka stejnou částí ruky?) a **vzdálenost konců**.
K tomu `comparison.png` z ggplot2: šipky ze startů do konců, barva = model.

### První čísla (realistická ruka, kapka R = 4 mm, start na prstu)

| dvojice | shoda oblastí | vzdálenost konců |
|---|---|---|
| L0 vs L1 | 100 % | 3,8 mm |
| L0 vs L2 | 100 % | 1,3 mm |
| L1 vs L2 | 100 % | 8,0 mm |

Všechny tři se shodnou, kudy kapka uteče, a rozejdou se v tom, jak daleko dojde.
To je konzistentní s tím, že L0 a L1 se liší hlavně v tom, jestli se kapka vůbec
pohne, ne v tom, kterým směrem.

**Pozor na interpretaci:** shoda oblastí 100 % při 4 kapkách není výsledek, je to
kontrola, že aparát běží. Skutečné srovnání potřebuje desítky startů, a to už je
na L2 pomalé.

---

## Čistý test: hladký svah bez chlupů

Tohle je jediné místo, kde jde L1 opravdu změřit — L2 chlupy neumí, takže na
chlupaté ruce není s čím srovnávat. Rovinný svah 15°, kapka z (20, 40) mm.

| $R$ | L1 délka | L2 délka | kritérium |
|---|---|---|---|
| 2,0 mm | 0 | 0 | 0,15 |
| 3,0 mm | 0 | 0 | 0,34 |
| 4,0 mm | 0 | 0 | 0,60 |
| 5,0 mm | 0 | 0 | 0,94 |
| 6,0 mm | 9,2 mm | 0,3 mm | 1,36 |

Kritérium nad 1 znamená, že se kapka pohne. Na prahu se obě úrovně shodnou
(R ≤ 5 stojí), a rozcházejí se jen kousek nad ním.

### Co dalo zabrat

Retenční kritérium bylo v L1 a L2 odvozené dvakrát a **lišilo se faktorem
řádu 4**. To se pozná jen tak, že se obě strany převedou na stejnou veličinu:
L2 počítala tlak přes kontaktní plochu, ale jako hnací člen brala tlakový rozdíl
* přes průměr kapky navíc. Když se to převede na síly, L2 přeceňovala hnací
sílu faktorem $2\pi a^3/V$, pro kapku 4 mm asi 4,4×.

Řešení: obě úrovně volají :mod:`ruka.flow.capillary`, kde je odvození jednou a
převod mezi silou a tlakem je explicitní. Tím se kritéria srovnala na chlup.

Druhá chyba byla v relaxaci L2. Mobilita $h^2$ vtáhla kapalinu do špičky a
kapka se scvrkla na třetinu plochy. A když se do tlakového pole pustila
kapilarita, její gradient byl **49× strmější** než hydrostatický (na 0,5 mm
mřížce je to numerický důsledek, ne fyzika) a kapka se roztrhla. Relaxace proto
běží jen na hydrostatice a kapilarita určuje tvar při inicializaci.

## Mapa povodí: všechny tři úrovně

Stejná ruka, kapka R = 6 mm, mřížka 0,5 mm. L0 nemá prahy, L1 a L2 mají.

| | L0 (57 startů) | L1 (57 startů) | L2 (26 startů) |
|---|---|---|---|
| uteče | 57 | 33 | 5 |
| uvízne | 0 | 14 | 21 |
| nedojde nikam | 0 | 10 | 0 |
| medián délky | 29 mm | 6 mm | 3 mm |

L1 a L2 se shodnou na **kvalitativním závěru**: na chlupaté ruce většina kapek
uvízne, jen menšina dojede na okraj. L0 tohle neumí vůbec — náhodná procházka
po mřížce nikdy nemá důvod zůstat stát.

Rozdíl mezi L1 a L2 je v podílu: L1 nechá utéct 58 %, L2 jen 19 %. To je
konzistentní s nálezem ze sweepu (L2 se po každém kousku zastaví, L1 jede dál),
a znamená, že **skutečná odpověď je někde mezi nimi** — pravděpodobně blíž L2,
protože skutečná kapka se při pohybu deformuje.

Změřit to nelze bez reálného videa. Do té doby je správná formulace „na ruce
většina kapek uvízne", ne „uvízne 19 %" ani „uvízne 58 %".

## Mapa povodí: L0 versus L1

Stejná ruka, stejných 57 startů (rozestup 15 mm), stejný seed. Kapka R = 6 mm
(L1 potřebuje velkou kapku, aby se hýbala).

| | L0 | L1 |
|---|---|---|
| uteče z ruky | 57 | 33 |
| uvízne (pinning) | 0 | 14 |
| nedojde nikam (max kroků) | 0 | 10 |
| medián délky | 29 mm | 6 mm |
| rozptyl konců | 47 mm | 53 mm |

**L0 nemá jak uvíznout.** Kapka vždycky někam dojde, protože náhodná procházka
po mřížce nikdy nemá důvod zůstat stát. L1 uvízne ve 14 případech z 57 — a to
ne na vrcholcích, ale v žlábcích a sedlech, kde je spád menší než retence.

To je fyzikální obsah, který L1 přináší a L0 neumí. Zároveň to znamená, že
**mapa povodí z L0 je optimistická**: ukazuje, kam by kapka dojela, kdyby ji nic
nezastavilo. Skutečná ruka má místa, kde se voda zastaví, a ta v L0 neexistují.

Rozptyl konců je u obou podobný (47 vs 53 mm), protože ho určuje hlavně
geometrie — kam odtékají meziprstní štěrbiny.

## Pattern chlupů rozhoduje o předvídatelnosti, ne o cíli

Realistická ruka, 30 startů, 8 replik na start (240 kapek na pattern), hustota
25 chlupů/cm², stejný seed. „Nejistý start" znamená, že méně než 80 % replik
skončí stejně (podle prstu).

| pattern | medián purity | nejistých startů | rozptyl konců |
|---|---|---|---|
| poisson (náhodný) | 0,88 | **43 %** | 6,6 mm |
| distal | 1,00 | 33 % | 1,3 mm |
| radial | 1,00 | 37 % | 6,4 mm |
| vortex | 1,00 | **23 %** | 1,9 mm |
| feather | 0,88 | 40 % | 1,6 mm |
| aligned | 1,00 | 27 % | 1,2 mm |

**Patterny s jasným směrem (vortex, aligned) dělají osud předvídatelnějším;
náhodný pattern ne.** Rozdíl 23 % vs 43 % je větší než rozptyl mezi
nezávislými seedy (ověřeno na třech: poisson 22–39 %, vortex 17–22 %).

Pozor na interpretaci: to není důkaz, že chlupy na skutečné ruce takhle fungují.
Je to výsledek modelu L0 s parametrem `--barrier 1.5`, a ten parametr je odhad.
Co to ale ukazuje je, že **aparát umí rozdíl mezi patterny změřit** — a že ten
rozdíl není v tom, kam kapka dojede, ale jak spolehlivě to lze předpovědět.

## Souhlasí L1 a L2? Záleží na tom, co se ptáš

Devět sklonů (0–60°) × čtyři velikosti kapky (R = 3–6 mm), rovinný svah bez
chlupů, 36 případů. Skript `scripts/slope_sweep.py`.

| otázka | shoda |
|---|---|
| pohne se kapka vůbec? | **33/36 = 92 %** |
| jak daleko dojde, když se pohne? | L2 ujede medián **9 %** toho co L1 |

Rozdíl není chyba v jednom z modelů, je to rozdíl v tom, co ta která úroveň
řeší:

- **L1 je tuhé těleso.** Jakmile váha převýší retenci, dá se do pohybu a
  nezastaví se, dokud nedojde na okraj. Má jen tři stavy: stojí, jede, je mimo.
  Proto v tabulce výš skoro vždycky `max_steps` — kapka jede po celou dobu
  výpočtu.
- **L2 je pole tloušťky.** Kapka se při pohybu deformuje a část hybnosti
  spotřebuje na přelévání, takže se po každém kousku zastaví a musí být
  tlakovým rozdílem znovu postrčena. Odtud `stuck` u většiny případů.

**Co z toho plyne pro projekt:** na otázku „pohne se kapka?" se dá věřit oběma
úrovním. Na otázku „jak daleko dojde?" ani jedné, dokud neproběhne kalibrace.
Poměr 9 % je natolik velký, že ho nemůže vysvětlit zaokrouhlení ani nastavení
jednoho parametru — je to strukturální rozdíl mezi tuhým a deformovatelným
modelem.

Tohle je přesně ten druh výsledku, který má cenu zapsat i když není hezký:
kdyby se v reportu objevilo jedno číslo „délka cesty", vydávalo by za víc, než
model umí.

## Co je potřeba doladit

1. **Rozdíl v délce cesty mezi L1 a L2** je strukturální (9 %). Buď L1
   potřebuje tření, které ho zastaví, nebo L2 potřebuje setrvačnost. Rozhodnout
   to nejde bez kalibrace — to je otázka, kterou musí zodpovědět reálné video.
2. **Kalibrace $\beta$ v L0** na skutečnou hysterezi, aby L0 a L1 měly stejnou
   fyzikální stupnici. Zatím je $\beta$ bezrozměrné číslo.
3. **L2 je pomalé** na dávky (2,8 s/kapku). Na srovnání s desítkami startů to
   nestačí; chce to buď zúžit doménu na okolí kapky, nebo omezit na hladký svah
   bez ruky, kde je to fyzikálně nejcennější test.
