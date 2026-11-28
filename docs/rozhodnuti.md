# Rozhodnutí a jejich odůvodnění

Záznam voleb, které určují podobu projektu. Ke každému: co jsme zvolili, proč, a
co by se změnilo, kdybychom zvolili jinak. Když se rozhodnutí změní, nemazat —
připsat nové s datem.

---

## R1 — Kapka se pokládá na povrch, nekapeme ji

**Volba.** Kapka začíná v klidu na povrchu, bez dopadu.

**Proč.** Otázka projektu je „kudy poteče", ne „co se stane při dopadu". Dopad
přidává rozstřik, odraz a víc kapek — tři jevy, které by zastínily to, co
zkoumáme. Navíc kalibrace z videa je u položené kapky mnohem čistší.

**Kdyby jinak.** Model by potřeboval dynamiku dopadu (Weberovo a Ohnesorgovo
číslo), rozstřikové kapičky jako samostatné objekty, a kalibraci by komplikoval
fakt, že kapka po dopadu není jedna.

---

## R2 — Chlupy jsou tuhé překážky s orientací, plus ohyb a slepování

**Volba.** Chlup je úsečka s orientací, délkou, průměrem a tuhostí. Umí se ohnout
a přitom posunout kapku; dva mokré chlupy se mohou slepit.

**Proč.** Ohyb a slepování nejsou kosmetika — jsou to mechanismy, kterými chlupy
ovlivňují směr. Bez nich by chlupy byly jen statické překážky a pattern by
nemohl „učit" kapku, kudy má téct. Výpočetně jde o ~10⁴ objektů, což je
zvládnutelné.

**Kdyby jinak.** Pouze tuhé překážky by daly slabší efekt patternu a hlavní
otázka projektu by zůstala nezodpovězená. Pouze pole hustoty a směru by bylo
rychlé, ale „tvar chlupu" by z modelu zmizel.

---

## R3 — Simulační jádro v Pythonu (numpy, numba pro horkou smyčku)

**Volba.** Python + numpy, numba pro vnitřní smyčku L1. Analýza a grafy v R.

**Proč.** numpy je na vektorované simulace tisíců kapek nejlepší nástroj, který
máme. R by na 1000 běhů s iterativním vývojem geometrie bylo pomalé. Rozhraní
mezi jazyky je **tabulka výsledků** (CSV/parquet), ne volání kódu — R jen čte
výsledky a kreslí.

**Ověřeno.** Kola pro Python 3.14 existují: numpy 2.5.5, scipy 1.18,
matplotlib 3.11, numba 0.68. Kdyby numba selhala, L1 pojede vektorovaně v numpy.

**Kdyby jinak.** R + Rcpp by dal jeden jazyk pro všechno, ale vývoj geometrie a
patternů by byl pomalejší a méně čitelný. Čisté R by bylo nejjednodušší na
údržbu, ale u L1 by narazilo na výkon.

---

## R4 — „1000×" znamená obojí: repliky i mřížku startů

**Volba.** Dva typy experimentu: 1000 replik z téhož bodu, a mřížka startovních
bodů přes celou ruku.

**Proč.** Jsou to dvě různé otázky. Repliky měří **rozptyl** (jak moc záleží na
šumu), mřížka měří **povodí** (jak moc záleží na startu). Obě jsou zajímavé a
dohromady dávají mapu nepředvídatelnosti: kde je rozptyl velký, tam je start
rozhodující.

**Kdyby jinak.** Jen repliky by daly historii jedné cesty. Jen mřížka by dala
mapu bez informace o stabilitě.

---

## R5 — YAML je zdroj pravdy, webový editor jen renderuje

**Volba.** Ruka je YAML soubor. Webová stránka ho načte, ukáže posuvníky a
náhled, a uloží zpět do YAML.

**Proč.** Když LLM edituje YAML, změna je verzovatelná, diff je čitelný a
reprodukovatelná. Kdyby zdrojem pravdy byl stav webového editoru, nešlo by
zjistit, z čeho vzniklo konkrétní číslo v článku.

**Kdyby jinak.** Interaktivní editor bez YAML by byl příjemnější pro Fráňu, ale
LLM by do něj sahala špatně a historie změn by se ztratila.

---

## R6 — Chlupy z fotky: automatika + ruční obtahování

**Volba.** Fotka z mobilu s pravítkem. Automatická extrakce (structure tensor pro
směr, kontrast pro hustotu) a ruční obtahování v ROI jako rovnocenná cesta.

**Proč.** Chlupy jsou tenké, málo kontrastní a kůže má vlastní texturu. Čekám
částečný úspěch automatiky, ne úplný. Ruční obtahování je pojistka, která
nezdrží projekt, když automatika selže.

**Kdyby jinak.** Jen automatika by mohla skončit slepou uličkou. Jen ruční by
bylo pracné a subjektivní.

---

## R7 — Reálný pokus jako kalibrační trať

**Volba.** Kápneme skutečnou kapku, natočíme shora, z videa vytáhneme trajektorii
a porovnáme se simulací.

**Proč.** Bez reálného měření je simulátor jen hra. Kalibrace z videa dá
trajektorii s chybou řádu milimetru — na ověření řádových předpovědí („poteče
doleva", „zasekne se v meziprstí") to stačí, na ověření rovnic ne.

**Kdyby jinak.** Simulace by zůstala nefalzifikovatelná a nebylo by poznat, kdy
je model mimo.

---

## R8 — První dodávka: fyzika + abstraktní ruka

**Volba.** Nejdřív `docs/fyzika.md` a běžící abstraktní ruka s heatmapou.

**Proč.** Chceme vidět výsledek hned a mít na čem stavět. Skelet bez běžícího
kódu by byl jen seznam souborů.

**Kdyby jinak.** Fyzika bez kódu by byla rychlá, ale abstraktní. Kód bez fyziky
by byl slepý.

---

## R9 — Rozlišení mřížky 0,5 mm není rozlišení chlupů

**Volba.** Výškové pole v M0 na 0,5 mm; chlupy jsou vektorové objekty.

**Proč.** Průměr chlupu 0,1 mm je pětkrát pod rozlišením mřížky. Rasterizovat
chlupy do výšky by znamenalo tvrdit, že model má rozlišení, které nemá. Chlupy
proto působí silami na kontaktní linii, ne tvarem terénu.

**Důsledek.** Model umí odpovědět na „kudy poteče", ale ne na „jak přesně vypadá
kontaktní linie kolem jednoho chlupu". To je vědomé omezení.
