# Kalibrační trať

Jak změřit skutečnou kapku a porovnat ji se simulací. Tohle je jediná část
projektu, kde se model potkává s realitou, a proto je potřeba ji udělat
poctivě — včetně toho, co změřit *nelze*.

## Co potřebuješ

- mobil s kamerou, nejlépe 60 fps (30 fps stačí, ale rychlé kapky rozmazává),
- injekční stříkačku nebo kapátko (kapka R = 2–6 mm odpovídá 20–280 µL),
- stativ nebo cokoli, co udrží telefon kolmo nad rukou,
- papírové pravítko přiložené k dlani ve stejné rovině — bez něj nejde určit
  px/mm a čísla v milimetrech jsou nesmysl,
- ruku opřenou tak, aby se nehýbala (druhá ruka nebo kniha).

## Protokol

1. Polož ruku hřbetem nahoru, zápěstí na stole, prsty mírně dolů.
2. Přilož pravítko podél ruky, ne pod ni: musí být vidět ve stejném snímku.
3. Spusť nahrávání, chvíli počkej (prvních ~0,5 s se použije jako pozadí).
4. Kápni kapku z výšky 2–3 mm — ne z výšky, jinak se rozstříkne.
5. Nech ji dojet, dokud se nezastaví nebo nespadne.
6. Opakuj 10× z různých míst. Jedno video nestačí: rozptyl je předmět měření.

## Zpracování

```bash
# snímky z videa (ffmpeg je nejjednodušší cesta)
ffmpeg -i pokus.mp4 -vf fps=30 frames/f%04d.png

# změření px/mm: na snímku změř pravítko, např. 20 mm = 80 px -> 4.0
ruka calibrate hands/realistic_v1.yaml \
  --frames frames/*.png --px-per-mm 4.0 --fps 30
```

Výstup: `out/calibration/measured.csv`, `comparison.json` s Fréchetovou
vzdáleností a `calibration.png` s oběma drahami.

## Co z toho jde a co ne

**Jde:** ověřit řádové předpovědi. „Kapka R = 4 mm se na dlani nepohne."
„Kapka z kloubu sjede do meziprstí, ne na koneček." „Větší kapka dojede dál."
Na tyhle otázky stačí trajektorie s chybou řádu milimetru.

**Nejde:** ověřit rovnice. Video z mobilu dá polohu s chybou 1–2 mm, simulace
má vlastní chybu zanedbané fyziky, a jejich rozdíl nejde rozložit na podíly.
Kalibrace tedy *falzifikuje*, ne *verifikuje*.

## Kde to selhává a co s tím

| problém | projev | řešení |
|---|---|---|
| chybí pravítko | px/mm je odhad, čísla nesedí | vždy pravítko v záběru |
| špatný počátek | celá dráha posunutá | `origin_px` v `track_from_frames` |
| odlesk na kůži | tracker skočí na odlesk | `min_confidence`, nebo obtáhnout ručně |
| kapka se rozstříkne | víc blobů | kápnout z 2–3 mm |
| ruka se hýbe | pozadí nesedí | zafixovat ruku, nebo trackovat ruku zvlášť |

Když automatické trackování selže, `calibrate` to řekne: prázdná trajektorie
nebo označené skoky. Pak je správná odpověď obtáhnout dráhu ručně a uložit ji
jako CSV (`t_s,x_mm,y_mm,confidence`) — `calibrate --track-csv` ji přijme.

## Co je potřeba doladit

1. **Tracker neumí trackovat ruku.** Pokud se ruka hýbe, pozadí přestane
   platit. Řešení je trackovat výrazné body na kůži a odečítat jejich pohyb.
2. **Práh tmavosti je pevný** (45 % maxima rozdílu). Na tmavé kůži nebo
   silném osvětlení to nemusí sedět; chtělo by to adaptivní práh.
3. **Chybí skutečné měření.** Všechny testy trackeru jsou na syntetických
   snímcích. Dokud neproběhne reálný pokus, je kalibrace připravená, ne
   provedená.
