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
| L1 fyzikální kapka | **ne** | M3 |
| editor, fotka, kalibrace | **ne** | M4–M6 |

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

Měřeno na `abstract_v1`, sklon 15°, chlupy `distal` (20/cm²), $\beta = 3$:

| start | medián konce | rozptyl konců | kam dojede |
|---|---|---|---|
| (40, −5) hřbet dlaně, 200 replik | x ≈ 116, y ≈ −17 | 14 mm | meziprstí mezi ukazováčkem a prostředníčkem |
| (50, 5) na šlaše | x ≈ 113, y ≈ +17 | — | meziprstí mezi prsteníčkem a malíčkem |
| (120, −9) střed prostředníčku | x ≈ 130 | 5,5 mm v y | napůl koneček, napůl bok prstu |
| (90, 50) palec | x ≈ 102, y ≈ 45 | 2 mm | okraj dlaně |

Mapa povodí (95 startů, rozestup 10 mm) dala toto rozdělení konců: 46× bok
prstu, 39× meziprstí, 5× koneček, 5× okraj dlaně. To je fyziologicky uvěřitelné
— voda z hřbetu ruky odtéká hlavně meziprstními štěrbinami a po stranách prstů,
ne po špičkách.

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
3. **Rozlišení.** 0,5 mm je pro meziprstní štěrbinu širokou 2–3 mm hrubé.
   Zvětšení rozlišení na 0,25 mm je levné a mělo by se udělat před kalibrací.
4. **Konec vs. uvíznutí.** Zatím všechny kapky končí na okraji, protože pinning
   je vypnutý (`--stick 0`). S pinningem se objeví i „uvízla" a mapa povodí
   dostane druhý rozměr.

---

## Struktura kódu

```
src/ruka/
  geometry/   spec.py → build.py → grid.py → export.py
  hair/       field.py (HairField, HairTensor), patterns.py
  flow/       l0.py (simulate_one, simulate_batch, DropTrace)
  experiment/ design.py (kde startovat), run.py, store.py
  viz/        heatmap, section, surface3d, paths, basins
```

Klíčové typy: `Grid` (výškové pole), `HairField` (chlupy jako objekty),
`HairTensor` (chlupy jako pole pro rychlý dotaz), `DropTrace` (jedna cesta),
`FlowParams` (všechny parametry modelu na jednom místě), `L0Experiment`
(dávka + metadata).

`FlowParams` je dataclass — každý experiment ho uloží do `meta.json`, takže
číslo v článku jde vždy dohledat zpět k parametrům, které ho vyrobily.
