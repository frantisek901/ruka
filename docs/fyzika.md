# Fyzika kapky na hřbetu ruky

Pracovní rozbor procesů, které budeme modelovat. Není to učebnicový text a
nejsou to definitivní rovnice — je to soupis toho, co musí model umět
reprezentovat, s řádovými odhady, aby šlo poznat, kdy je model mimo.

Cílová otázka: **když kápnu sem, kudy poteče — a jak moc to závisí na tom, kam
kápnu, jak velkou kapku dám a jak vypadá pattern chlupů?**

Inspirace: scéna z Jurského parku, kde Malcolm kápne vodu na hřbet ruky a ptá
se, kam poteče. Odpověď nikdo nezná, protože jde o deterministický systém
citlivý na počáteční podmínky. Přesně to je předmět projektu: neuhodnout cestu,
ale změřit, jak silně ji určuje start a pattern chlupů.

---

## 1. Geometrie a gravitace

Hřbet ruky je výškové pole $Z(x,y)$ nad rovinou stolu. Kapka se sbírá v údolích:

- **mezi šlachami** na hřbetu — mělké žlábky, 1–2 mm hluboké, 3–5 mm široké,
- **v meziprstních kanálech** — nejsilnější „údolí" na ruce, hluboké 5–8 mm,
- **v prohlubni dlaně** — 5–10 mm pod klouby; na hřbetu ruky se neuplatní, ale
  při natočení dlaně nahoru ano,
- **mezi kloubem a prvním článkem prstu** — sedlo, na kterém se kapka často
  zastaví.

Na konvexních hranách (bok prstu, kloub) kontaktní linie **uvízne**: kapka
přeteče jen tehdy, když práce gravitace překoná kapilární bariéru. Vzniká
**diskrétní skok**, ne plynulý pohyb. Toto je první a nejdůležitější zdroj
„rozhodování" kapky.

Náklon a rotace ruky nejsou vlastností geometrie, ale gravitačního vektoru
v souřadnicích ruky. Díky tomu zůstává půdorys čitelný a mřížka pravoúhlá;
sklon $\alpha$ je jen jiný $\vec g$.

Volitelně: vibrace a třes ruky. Mechanicky jde o periodické překmitávání
pinningu — malé vibrace umí kapku „postrčit" přes hranu, kde by jinak zůstala.
Do modelu to patří jako přepínač, ne jako default.

---

## 2. Kapka a smáčení

Kapilární délka vody:

$$\ell_c=\sqrt{\frac{\gamma}{\rho g}}\approx 2{,}7\ \text{mm}$$

Kapky pod touto délkou se chovají jako koule, nad ní se placatí. Kontaktní úhel
vody na kůži je zhruba 60–90°, ale rozhodující veličina je **hystereze**:

$$\Delta\cos\theta=\cos\theta_r-\cos\theta_a,\qquad \Delta\cos\theta\approx 0{,}3\text{–}0{,}5$$

Retenční síla kontaktní linie (Furmidge):

$$F_{ret}\approx\gamma\, w\,\bigl(\cos\theta_r-\cos\theta_a\bigr)$$

kde $w$ je šířka kontaktní linie kolmo ke směru pohybu. Kritický poloměr pro
skluz je

$$\rho V g\sin\alpha=\gamma\,w\,\Delta\cos\theta$$

Síla hmotnosti roste jako $R^3$, retence jako $R$ — proto malé kapky drží a
velké jedou. Retence je integrál přes kontaktní linii, a ten dá pro kruhovou
patku faktorem $\pi$:

$$F_{ret}=\gamma\,\pi a\,\Delta\cos\theta,\qquad a=R\sin\theta$$

kde $a$ je poloměr kontaktní plochy. Pro $\Delta\cos\theta=0{,}5$ a dvě
velikosti kontaktního úhlu:

| sklon $\alpha$ | $R_{krit}$, $\theta=90°$ | $R_{krit}$, $\theta=60°$ |
|---|---|---|
| 15° | 4,1 mm | 6,9 mm |
| 30° | 3,0 mm | 5,0 mm |
| 60° | 2,3 mm | 3,8 mm |
| 90° | 2,1 mm | 3,5 mm |

Rozptyl mezi 2 a 7 mm není nejistota měření, ale důsledek modelu tvaru kapky:
plošší kapka má delší kontaktní linii a drží víc. Pro experiment proto volíme
$R$ = 2; 3; 4; 6 mm (objem položené kapky ≈ 10; 35; 83; 281 µL), aby první
ležela pod prahem i na svislé stěně a poslední byla nad ním i při 15°.

**Tabulka je odvozená, ne měřená.** Hodnoty počítá
`ruka.flow.capillary` a totéž kritérium používají L1 i L2, takže čísla
v simulaci musí sedět s tabulkou — pokud ne, je chyba v kódu, ne ve fyzice.
Test `tests/test_l1.py::test_crossover_is_between_two_and_three_millimetres`
to hlídá pro vodorovnou rovinu.

**Chlupy tento práh zvyšují**, ne snižují — pinning na překážkách přidává
bariéru. Reálná hranice na chlupaté ruce bude výš než na hladké kůži a to je
samo o sobě testovatelná předpověď.

---

## 3. Pohyb kapky

Čtyři režimy, v tomto pořadí:

1. **Pinning.** Kapka stojí, kontaktní linie je zachycená na heterogenitě nebo
   hraně. V modelu: $F_{grav}<F_{ret}$.
2. **Stick-slip.** Kapka se pohne, narazí na další pin, zastaví se. Vzniká
   schodovitá trajektorie — přesně to, co je vidět na videu.
3. **Plynulé klouzání.** Kapka jede po svahu, kontaktní linie se deformuje do
   podkovy. Směr je dán gradientem $Z$ a vektorem $\vec g$.
4. **Pearling.** Za dostatečného tahu se zadní kontaktní linie nestabilizuje,
   kapka vytahuje ocásek a odtrhne za sebou menší kapku. Pro model je to
   ztráta hmoty, ne kosmetika.

Nestabilita zadní linie vede k **fingeringu**: jazyk vody vyběhne dopředu a
kapka se v bifurkačním bodě rozhoduje mezi dvěma směry. Tady vzniká path
dependency. V L1 to není emergentní jev z rovnic, ale explicitní rozhodovací
pravidlo s šumem — a to je potřeba v dokumentaci říct nahlas.

---

## 4. Chlupy

### 4.1 Tři režimy podle poměru velikostí

| poměr | co chlup dělá |
|---|---|
| $d_{hair}\ll R$ | pin a lokální topografie; kapka ho obejde |
| $d_{hair}\sim R$ | přepážka; kapka musí obejít nebo přelít |
| $d_{hair}\gg R$ | vodič; kapka teče **po** chlupu snáz než přes něj |

Třetí režim je jádro projektu. Chlup je pro kapku „kolejnice": voda se drží
kapilárou podél něj, protože kontaktní linie má menší práci, když se ohne podél
osy. Orientace chlupů proto tvoří **vektorové pole anizotropní vodivosti**.

### 4.2 Mechanika

**Ohyb.** Chlup je vetknutý nosník. Síla na konci:

$$F_{bend}=\frac{3EI\,\delta}{L^3},\qquad I=\frac{\pi d^4}{64}$$

Pro $d=0{,}1$ mm, $L=8$ mm, $E\approx 3$ GPa, $\delta=2$ mm vychází
$F_{bend}\approx 6\cdot10^{-5}$ N. Tah kapky $R=3$ mm na sklonu 15° je
$\rho V g\sin\alpha\approx 3\cdot10^{-5}$ N. **Stejný řád** — chlupy se tedy
ohýbají, ale ne bez odporu. To je fyzikálně nejzajímavější režim a měl by být
default.

**Slepování.** Dva mokré chlupy k sobě přitahuje meniskus. Síla je řádu
$\gamma d$ ≈ $7\cdot10^{-6}$ N na kontakt; když je chlup ohnutý do 2 mm od
souseda, slepí se. Vznikne kanál, který vede další vodu. Toto je pozitivní
zpětná vazba: první kapka připraví cestu druhé. Proto je „mokrá vs. suchá ruka"
samostatný přepínač — kumulativní smáčení mění výsledky mezi běhy.

**Návrat.** Chlup se po průchodu kapky nevrací okamžitě. Modelujeme relaxaci
s časovou konstantou, nebo (jednodušeji) stav „ohnutý/mokrý" s decayem.

### 4.3 Reálné hodnoty

Hustota na hřbetu ruky: řádově 10–40 chlupů na cm², délka 5–15 mm, průměr
0,06–0,12 mm. Přesné hodnoty pro konkrétní ruku změříme z fotky (M5).

**Průměr chlupu je hluboko pod rozlišením výškové mřížky** (0,5 mm v M0). Proto
chlupy nikdy nejsou součástí $Z(x,y)$ — jsou to vektorové objekty, které působí
silami na kontaktní linii. To je klíčové architektonické rozhodnutí: kdybychom
je rasterizovali do výšky, model by tvrdil, že má rozlišení, které nemá.

---

## 5. Prostředí a stochastika

Šum, který systém amplifikuje:

- **kontaktní úhel** — lokální variace $\pm5°$,
- **heterogenita pokožky** — mikroskopické jamky, jizvy, póry,
- **rozmístění chlupů** — Poissonovsky náhodné, ne mřížka,
- **počáteční poloha kapky** — i „stejný bod" má nejistotu $\pm0{,}5$ mm.

Systém tyto fluktuace zesiluje: dvě kapky, které startují 0,5 mm od sebe, mohou
skončit na opačných stranách ruky. To není vada modelu — to je výsledek, který
chceme měřit (mapa povodí, mapa nepředvídatelnosti).

Volitelně: **odpařování**. Za dobu průchodu ruky (sekundy) je ztráta hmoty
zanedbatelná; za minuty už ne. Default: vypnuto.

---

## 6. Co vědomě vynecháváme

| jev | proč | co by se změnilo |
|---|---|---|
| rozstřik při dopadu | kapku pokládáme, nekapeme | jiné počáteční podmínky, víc kapek |
| vnitřní proudění | kapka je tuhé těleso s kontaktní plochou | jiné tvary kontaktní linie |
| odpařování | sekundy vs. minuty | zmenšování kapky během cesty |
| pot a maz | jen konstantní posun kontaktního úhlu | systematičtější smáčení |
| růst chlupů | mimo časové měřítko | — |
| pružnost kůže | kůže je tuhá | jiná odezva na tlak kapky |

Každé vynechání je vědomé a je v modelu zaznamenané. Kdybychom je potichu
zapomněli, model by tvrdil víc, než umí.

---

## 7. Tři úrovně modelu

| úroveň | co to je | k čemu |
|---|---|---|
| **L0** | anizotropní náhodná procházka po výškovém poli s cenovou funkcí | tisíce běhů, mapa povodí |
| **L1** | lagrangiánská kapka s konečnou kontaktní plochou a silovou bilancí | hlavní fyzikální model |
| **L2** | tenkovrstvý lubrikační model | referenční ověření L1 na hladkém povrchu |

L0 a L1 sdílí geometrii, pole chlupů a výstupní formát. L2 slouží k tomu, abychom
věděli, jak velkou chybu dělá L1 v tom nejjednodušším případě — bez chlupů, na
hladkém nakloněném povrchu.

L1 **není** Navier–Stokes. Je to fenomenologická silová bilance. Rozdíl je
podstatný a musí být v každém výstupu zmíněný.

---

## 8. Otevřené otázky pro M1/M2

1. Má být abstraktní ruka symetrická, nebo hned asymetrická s palcem a různými
   délkami prstů? *Návrh: asymetrická, symetrie by zakryla zajímavé chování.*
2. Mají chlupy na prstech jinou orientaci než na hřbetu? *Návrh: ano, a je to
   parametr — je to přesně ten pattern, který chceme zkoumat.*
3. Kde simulace končí: koneček prstu, okraj dlaně, zápěstí, uvíznutí?
   *Návrh: všechny čtyři jako kategorie s vlastní barvou v mapě povodí.*
