# Běžící prototyp

Co je hotové, jak to spustit a co z toho zatím plyne. Toto je stav k milníku
**M0–M2**; fyzikální rozbor je v [fyzika.md](fyzika.md), rozhodnutí
v [rozhodnuti.md](rozhodnuti.md).

---

## Co umí

| vrstva | stav | poznámka |
|---|---|---|
| geometrie ruky z YAML | hotovo | SDF primitiva, mřížka 0,5 mm, náklon jako gravitační vektor |
| export s dohledatelností | hotovo | `hand.npz` + `manifest.json` s hashem specu i dat |
| pole chlupů | hotovo | šest patternů, směrová vodivost, předpočítaný tensor |
| L0 tok kapky | hotovo | vážená náhodná procházka s pinningem a cenou za chlupy |
| experiment runner | hotovo | dávky, ukládání, shrnutí, reprodukovatelnost přes seed |
| mapy povodí a překryv cest | hotovo | dva režimy podle otázky |
| L1 fyzikální kapka | hotovo | silová bilance, sdílená retence s L2 |
| L2 pole tloušťky | hotovo | referenční, chlupy neumí |
| webový editor | hotovo | YAML + posuvníky, náhled, bezpečný zápis |
| fotka, kalibrace | **ne** | M5–M6 |

---

## Příkazy

```bash
# náhled geometrie
ruka info hands/abstract_v1.yaml
ruka render hands/abstract_v1.yaml

# 200 kapek z jednoho místa: měří rozptyl
ruka run hands/abstract_v1.yaml --mode replicate -n 200 --start 40,-5 --seed 42

# mřížka startů přes celou ruku: měří povodí
ruka run hands/abstract_v1.yaml --mode basins --spacing 10 --seed 42

# co je uložené
ruka experiments
ruka show out/results/basins

# srovnání modelů
ruka compare hands/realistic_v1.yaml --models L0 L1 L2 -n 4

# editor ruky v prohlížeči
ruka serve hands/realistic_v1.yaml
```

Parametry, které jde měnit z příkazové řádky: `--beta` (jak deterministický tok
je), `--stick` (práh pinningu), `--barrier` (cena za přejetí chlupu napříč),
`--hairs` (pattern), `--density` (hustota chlupů).

---

## Dva režimy a co měří

**`--mode replicate`** dává N kapek na jedno místo (s šumem `--jitter`).
Výsledkem je **rozptyl**: jak moc záleží na náhodě.

**`--mode basins`** dává mřížku startů přes celou ruku. Výsledkem je **mapa
povodí**: jak moc záleží na tom, kam kápneš. Jedna kapka na bod, takže mapa
nezachycuje nejistotu — ta je předmětem replik.

Dohromady odpovídají na otázku projektu: kde na ruce je osud kapky dán tvarem
ruky, a kde ho rozhoduje šum.

---

## První čísla

Měřeno na `abstract_v1`, sklon 15°, chlupy `distal` (20/cm²), $\beta = 3$,
200 replik na start, seed 42. „Rozptyl" je směrodatná odchylka koncových bodů
v rovině stolu.

| start | medián konce | rozptyl | kam dojede |
|---|---|---|---|
| (40, −5) hřbet dlaně | x 116, y −17 | 12,2 mm | 159× meziprstí, 41× bok prstu |
| (50, 5) na šlaše | x 113, y +17 | 8,7 mm | 138× meziprstí, 62× bok prstu |
| (120, −9) střed prostředníčku | x 130, y −17 | 7,9 mm | 196× meziprstí, 4× koneček |
| (90, 50) palec | x 102, y +45 | 2,5 mm | 200× okraj dlaně |

Stejná měření na realistické ruce (jiný tvar, stejné starty) dají jiné
rozdělení — a to je samo o sobě informace:

| start | medián konce | rozptyl | kam dojede |
|---|---|---|---|
| (40, −5) | x 120, y −18 | 12,7 mm | 172× bok prstu, 28× meziprstí |
| (120, −9) | x 131, y −2 | 9,5 mm | 182× bok prstu, 18× koneček |
| (90, 50) | x 102, y +46 | 1,4 mm | 199× okraj dlaně |

**Pozor na čtení těchto tabulek:** stejný start na dvou rukou vede na opačnou
stranu (u abstraktní ruky 159× meziprstí, u realistické 172× bok prstu).
To je přesně to, co projekt zkoumá — ale znamená to, že čísla se nesmí
přenášet mezi modely ruky. Vždycky je potřeba říct, na které ruce.

Dvě věci, které platí pro obě ruce: **palec je nejdeterminističtější** (rozptyl
1,4–2,5 mm oproti 12 mm na dlani) — je široký a má jednoznačný spád k okraji,
zatímco hřbet dlaně je plochý a o směru rozhoduje šum. A **hřbet dlaně má
rozptyl přes 12 mm** na obou rukou, což je řádově víc než velikost kapky.

Mapa povodí (95 startů, rozestup 10 mm) dala toto rozdělení konců: 47× bok
prstu, 36× meziprstí, 6× koneček, 6× okraj dlaně. Voda z hřbetu ruky tedy
odtéká hlavně meziprstními štěrbinami a po stranách prstů, ne po špičkách.

### Rozcestí na hřebeni prstu

Kapka postavená přesně na temeno prstu (120, −8,5 — nejvyšší bod prostředníčku
v x = 120) se **rozdělí téměř na polovinu**: 91× sjede na jednu stranu, 109× na
druhou (bez chlupů) a směrodatná odchylka konce ve směru y je 8,3 mm. Přitom
rozdíl mezi oběma cestami je dán jen šumem v prvních krocích — hřeben je
**nestabilní rovnováha**.

Tohle je přesně Malcolmův bod a je to první netriviální výsledek projektu:

| chlupy | dolů (y−) | nahoru (y+) | sd konců |
|---|---|---|---|
| žádné | 91 | 109 | 8,3 mm |
| `distal` (20/cm²) | 132 | 68 | 7,8 mm |
| `poisson` (20/cm²) | 46 | 154 | 7,1 mm |

Robustnost ověřena na pěti nezávislých seedech (150 kapek na seed):

| chlupy | medián podílu dolů | rozsah mezi seedy |
|---|---|---|
| žádné | 0,53 | 0,47–0,55 |
| `distal` (20/cm²) | 0,69 | 0,65–0,71 |
| `poisson` (20/cm²) | 0,22 | 0,17–0,23 |

Rozsahy se **nepřekrývají**, takže rozdíl mezi patterny je větší než šum
z volby seedu. To je podmínka, bez které by celý výsledek byl jen jiné
náhodné číslo.

**Chlupy rozcestí nevymažou, ale vychýlí ho.** Stejná geometrie, stejný start,
stejný počet chlupů — a přesto se poměr stran otočí z 91:109 na 132:68, resp.
46:154. Pattern chlupů tedy není dekorace: rozhoduje, kterou stranu si kapka
vybere, i když je start symetrický.

Pozor na interpretaci: `distal` a `poisson` se liší i *mezi sebou*, ne jen proti
„bez chlupů". To znamená, že v L0 má směr chlupů vliv srovnatelný s náhodou
v jejich rozmístění — což je zajímavé, ale je to tvrzení o **modelu**, ne o ruce.
Ověřit to musí L1.

**Tato čísla nejsou fyzikální výsledek.** Jsou to čísla L0 s parametry, které
jsem zvolil, aby tok vypadal jako voda. Mají cenu jen potud, že ukazují, že
aparát funguje a že rozdíly mezi starty jsou velké. Až poběží L1 a kalibrace,
bude se k nim dát přiřadit chyba.

---

## Co je potřeba ověřit dřív, než uvěříme čemukoli

1. **Škálování $\beta$.** V L0 je $\beta$ volný parametr bez fyzikálního
   obsahu. Musí se navázat na skutečnou hysterezi kontaktního úhlu, jinak je
   „determinističtější tok" jen jiné číslo v příkazu.
2. **Cena za chlupy.** `--barrier 1.5` znamená „přejetí chlupu napříč stojí
   1,5 mm spádu". To je odhad řádu, ne měření. Plyne z odhadu v
   [fyzika.md](fyzika.md) §4.2, ale je potřeba ho porovnat s L1.
3. **Rozlišení.** *(ověřeno)* Meziprstní štěrbiny jsou 2–3 mm široké, takže
   0,5 mm mřížka jim dává 4–6 buněk — to je dostatečné. Kontrola při 0,25 mm
   dala stejnou geometrii (šířky štěrbin se liší o 0,25 mm, tedy jeden pixel)
   a posunula rozdělení konců jen o několik kapek, což je rastrový šum, ne
   systematická chyba. Cena: build 8×, simulace 3,7× delší (44 vs 12 ms/kapku).
   Default zůstává 0,5 mm; 0,25 mm pro finální běhy.
4. **Konec vs. uvíznutí.** Zatím všechny kapky končí na okraji, protože pinning
   je vypnutý (`--stick 0`). S pinningem se objeví i „uvízla" a mapa povodí
   dostane druhý rozměr.

---

## Webový editor

`ruka serve hands/*.yaml` spustí stránku s posuvníky pro sklon, výšku dlaně,
klenbu a ohnutí jednotlivých prstů. Posuvník mění ruku v paměti a překresluje
náhled; do souboru se zapíše, až když se zmáčkne Uložit.

Dvě věci, které to dělá bezpečným:

- **validace před zápisem**: nevalidní spec se zapíše do dočasného souboru,
  zvaliduje, a teprve pak přepíše originál. Soubor na disku je jediná kopie
  a rozbitý posuvník není záloha. Stalo se to při prvním psaní: uložení
  zapsalo soubor a pak spadlo na validaci, takže by uživatel přišel o ruku.
- **komentáře se ztratí**: PyYAML je neumí zachovat, takže zapsaný soubor
  začíná upozorněním. Editor je na zkoušení, ne na údržbu specu.

## Struktura kódu

```
src/ruka/
  geometry/   spec.py → build.py → grid.py → export.py
  hair/       field.py (HairField, HairTensor), patterns.py
  flow/       l0.py (simulate_one, simulate_batch, DropTrace)
  experiment/ design.py (kde startovat), run.py, store.py, compare.py
  web/        server.py (editor, standardní knihovna, žádný framework)
  viz/        heatmap, section, surface3d, paths, basins
```

Klíčové typy: `Grid` (výškové pole), `HairField` (chlupy jako objekty),
`HairTensor` (chlupy jako pole pro rychlý dotaz), `DropTrace` (jedna cesta),
`FlowParams` (všechny parametry modelu na jednom místě), `L0Experiment`
(dávka + metadata).

`FlowParams` je dataclass — každý experiment ho uloží do `meta.json`, takže
číslo v článku jde vždy dohledat zpět k parametrům, které ho vyrobily.
