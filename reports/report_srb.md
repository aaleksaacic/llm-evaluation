# Izvještaj o evaluaciji jezičkih modela (LLM)

## 1. Uvod i cilj evaluacije

Ovaj izvještaj predstavlja detaljnu analizu rezultata evaluacije četiri lokalno pokrenuta velika jezička modela (LLM) putem alata **Ollama** i okvira **lm-eval** (verzija `0.4.13`). Evaluacija je sprovedena 1. decembra 2026. godine nad tri standardna skupa zadataka (benchmarka) koji pokrivaju različite sposobnosti modela: matematičko rezonovanje (**GSM8K**), razumijevanje teksta sa diskretnim rezonovanjem (**DROP**) i faktografsko odgovaranje na pitanja (**TriviaQA**).

Analiza se zasniva na podacima prikupljenim u sirovim i obrađenim JSON datotekama u direktorijumu `evaluations/`, skripti za transformaciju i vizuelizaciju u notebooku `notebooks/01_evaluation.ipynb`, izvezenoj tabeli `output/evaluations.csv` i pratećim grafikonima u direktorijumu `output/charts/`.

---

## 2. Metodologija i konfiguracija eksperimenta

### 2.1. Tehničko okruženje i parametri evaluacije

Sve evaluacije su izvršene kroz skriptu `src/evaluation/evaluation.py` koristeći `lm_eval.simple_evaluate` sa backendom `local-chat-completions` (uz primjenu chat šablona modela, `apply_chat_template=True`). Zajednički parametri za svih 12 pokretanja bili su:

| Parametar | Vrijednost |
| :--- | :--- |
| Broj primjera po benchmarku (`limit`) | 30 |
| Broj primjera u kontekstu (`num_fewshot`) | 5 |
| Maksimalan broj generisanih tokena (`max_gen_toks`) | 2048 |
| Konkurentnost (`num_concurrent`) | 1 |
| Sjeme za slučajne brojeve (`random_seed` / `numpy_seed` / `fewshot_seed`) | 0 / 1234 / 1234 |

### 2.2. Korišteni benchmarkovi i metrike

1. **GSM8K (Grade School Math 8K)**
   - **Opis zadatka:** Tekstualni matematički problemi iz osnovne škole koji zahtijevaju višestepeno aritmetičko i logičko rezonovanje.
   - **Metrika:** `exact_match` sa dva filtera izdvajanja odgovora:
     - `strict-match` (traži strogi format `#### <broj>`),
     - `flexible-extract` (fleksibilno izdvajanje posljednjeg broja iz odgovora).
   - **Glavna prijavljena metrika:** `exact_match,flexible-extract` i pripadajuća standardna greška (`exact_match_stderr,flexible-extract`).
   - **Parametri generisanja:** `temperature: 0.0`, `do_sample: False`, sekvence zaustavljanja `['Question:', '</s>', '<|im_end|>']`.

2. **DROP (Discrete Reasoning Over Paragraphs)**
   - **Opis zadatka:** Čitanje pasusa i odgovaranje na pitanja koja zahtijevaju diskretne operacije (sabiranje, poređenje, brojanje, izdvajanje datuma ili pojmova).
   - **Metrike:** `em` (Exact Match — potpuno poklapanje odgovora) i `f1` (F1 mjera preklapanja tokena između generisanog i referentnog odgovora), uz standardne greške `em_stderr` i `f1_stderr`.
   - **Parametri generisanja:** sekvenca zaustavljanja `['.']`.

3. **TriviaQA**
   - **Opis zadatka:** Provjera opšteg znanja i činjenične tačnosti kroz kratka pitanja otvorenog tipa.
   - **Metrika:** `exact_match,remove_whitespace` (uz ignorisanje veličine slova i interpunkcije) i `exact_match_stderr,remove_whitespace`.
   - **Parametri generisanja:** `temperature: 0.0`, `do_sample: False`, sekvence zaustavljanja `['\n', '.', ',']`.

---

## 3. Pregled evaluiranih modela

Na osnovu metapodataka iz datoteka `evaluation.json`, u eksperimentu su učestvovala četiri modela različitih arhitektura, broja parametara i nivoa kvantizacije (svi u `gguf` formatu):

| Model | Familija | Broj parametara | Kvantizacija | Veličina na disku | Ukupno vrijeme (sva 3 testa) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `apriel:latest` | `llama` | 14.4B | Q4_K_M | 8.18 GB | 739.00 s |
| `glm-4.7-flash:latest` | `glm4moelite` | 29.9B | Q4_K_M | 17.71 GB | 1727.30 s |
| `llama3:latest` | `llama` | 8.0B | Q4_0 | 4.34 GB | 734.96 s |
| `qwen3.5:9b` | `qwen35` | 9.7B | Q4_K_M | 6.14 GB | 1325.37 s |

---

## 4. Sumarni pregled rezultata

U sljedećoj tabeli prikazani su objedinjeni rezultati iz `output/evaluations.csv` (dopunjeni preciznim vrijednostima iz `evaluation.json` tamo gdje zaokruživanje u CSV-u skriva detalje):

| Model | Benchmark | Vrijeme (s) | Vrijeme / uzorak (s) | Tačnost (Accuracy) | Stderr | F1 | Prazni odgovori (CSV) | ExactMatch (CSV) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `apriel:latest` | `gsm8k` | 194.84 | 6.49 | 0.67 (0.6667) | 0.09 | - | 0 | 34 |
| `apriel:latest` | `drop` | 423.76 | 14.13 | 0.00 (0.0000) | 0.00 | 0.00 (0.0033) | 0 | 0 |
| `apriel:latest` | `triviaqa` | 120.40 | 4.01 | 0.33 (0.3333) | 0.09 | - | 0 | 10 |
| `glm-4.7-flash:latest` | `gsm8k` | 1380.08 | 46.00 | 0.87 (0.8667) | 0.06 | - | 4 | 52 |
| `glm-4.7-flash:latest` | `drop` | 199.31 | 6.64 | 0.00 (0.0000) | 0.00 | 0.00 (0.0000) | 30 | 0 |
| `glm-4.7-flash:latest` | `triviaqa` | 147.91 | 4.93 | 0.00 (0.0000) | 0.00 | - | 30 | 0 |
| `llama3:latest` | `gsm8k` | 318.13 | 10.60 | 0.73 (0.7333) | 0.08 | - | 0 | 34 |
| `llama3:latest` | `drop` | 297.32 | 9.91 | 0.00 (0.0000) | 0.00 | 0.15 (0.1457) | 0 | 0 |
| `llama3:latest` | `triviaqa` | 119.52 | 3.98 | 0.60 (0.6000) | 0.09 | - | 0 | 18 |
| `qwen3.5:9b` | `gsm8k` | 857.40 | 28.58 | 0.30 (0.3000) | 0.09 | - | 42 | 18 |
| `qwen3.5:9b` | `drop` | 331.42 | 11.05 | 0.00 (0.0000) | 0.00 | 0.00 (0.0000) | 30 | 0 |
| `qwen3.5:9b` | `triviaqa` | 136.55 | 4.55 | 0.00 (0.0000) | 0.00 | - | 30 | 0 |

Napomena o kolonama **Prazni odgovori** i **ExactMatch** na benchmarku `gsm8k`: pošto `lm-eval` za `gsm8k` u `samples.json` bilježi po dva reda za svaki od 30 zadataka (po jedan za filter `strict-match` i `flexible-extract`, ukupno 60 zapisa), funkcija `extract_samples_info` u notebooku sabira oba filtera zajedno. Zbog toga na `gsm8k` maksimalna vrijednost u tim kolonama iznosi 60, a ne 30. Detaljno razdvajanje po filterima dato je u odjeljku 5.1 i odjeljku 8.

---

## 5. Detaljna analiza rezultata po benchmarkovima

![Tačnost po modelu i benchmarku](../output/charts/accuracy.png)

![Broj ExactMatch odgovora po modelu i benchmarku](../output/charts/exact_match.png)

### 5.1. GSM8K (matematičko rezonovanje)

Na benchmarku `gsm8k` sva četiri modela su ostvarila mjerljive rezultate, ali uz veoma izražene razlike između filtera `flexible-extract` i `strict-match`, kao i u udjelu praznih odgovora:

| Model | `flexible-extract` (od 30) | `strict-match` (od 30) | Prazni odgovori (od 30 uzoraka) | Tačnost među nepraznim odgovorima (`flexible-extract`) |
| :--- | :--- | :--- | :--- | :--- |
| `glm-4.7-flash:latest` | 26 / 30 (86.67%) | 26 / 30 (86.67%) | 2 / 30 | 26 / 28 (92.9%) |
| `llama3:latest` | 22 / 30 (73.33%) | 12 / 30 (40.00%) | 0 / 30 | 22 / 30 (73.3%) |
| `apriel:latest` | 20 / 30 (66.67%) | 14 / 30 (46.67%) | 0 / 30 | 20 / 30 (66.7%) |
| `qwen3.5:9b` | 9 / 30 (30.00%) | 9 / 30 (30.00%) | 21 / 30 | 9 / 9 (100.0%) |

Ključna zapažanja za `gsm8k`:
- **`glm-4.7-flash:latest`** je postigao ubjedljivo najbolju ukupnu tačnost (**0.87**, `stderr = 0.06`). Pored visoke tačnosti, jedini je uz `qwen3.5:9b` dosljedno poštovao traženi izlazni format `#### <broj>`, zbog čega su mu rezultati na `strict-match` i `flexible-extract` identični (26/30).
- **`llama3:latest`** zauzima drugo mjesto sa tačnošću **0.73** (`flexible-extract`), bez ijednog praznog odgovora. Međutim, na `strict-match` pada na 0.40 (12/30), što pokazuje da često daje tačan račun, ali bez strogog `####` završetka.
- **`apriel:latest`** postiže solidnih **0.67** na `flexible-extract` (20/30) i **0.47** na `strict-match` (14/30), takođe bez praznih odgovora.
- **`qwen3.5:9b`** ima najnižu ukupnu tačnost (**0.30**), ali je izuzetno značajan uvid iz `samples.json`: model nije vratio odgovor na 21 od 30 pitanja, dok je na preostalih **9 pitanja na koja je odgovorio ostvario 100% tačnosti (9/9)** i na `flexible-extract` i na `strict-match`.

### 5.2. DROP (razumijevanje teksta i diskretno rezonovanje)

Na benchmarku `drop` svi modeli su zabilježili **0.00 Exact Match (EM)**, što je vidljivo i na grafikonu tačnosti i na grafikonu ExactMatch odgovora. Međutim, analiza F1 rezultata i samih odgovora otkriva potpuno različite uzroke neuspjeha:

![F1 rezultat na DROP benchmarku](../output/charts/f1.png)

- **`llama3:latest`** je jedini model koji je ostvario relevantan parcijalni rezultat sa **F1 = 0.15** (`0.1457`, `stderr = 0.0318`), pri čemu je 16 od 30 uzoraka imalo `F1 > 0`. Uvid u `samples.json` pokazuje da je `llama3:latest` davao tačne ili djelimično tačne odgovore, ali u punim opisnim rečenicama (npr. *"The Oakland Raiders won the game"* umjesto referentnog *"Raiders"*), pa stroga metrika `em` nije mogla priznati pogodak.
- **`apriel:latest`** je dao svih 30 nepraznih odgovora, ali je ostvario zanemariv **F1 = 0.0033** (zaokruženo na `0.00` u CSV-u; samo 1 od 30 uzoraka sa `F1 > 0`). Model je u odgovorima ponavljao ili komentarisao zaglavlje skupa podataka (`"number,date,spans,worker_id,hit_id..."`) umjesto da direktno odgovori na pitanje.
- **`glm-4.7-flash:latest`** i **`qwen3.5:9b`** nisu generisali nijedan vidljiv odgovor (30/30 praznih odgovora), pa su im i EM i F1 jednaki `0.00`.

### 5.3. TriviaQA (opšte znanje)

Na benchmarku `triviaqa` do izražaja dolaze razlike u faktografskom znanju i stabilnosti generisanja kratkih odgovora:

- **`llama3:latest`** je bio najuspješniji sa tačnošću **0.60** (18/30 tačnih odgovora, `stderr = 0.09`) i bez praznih odgovora.
- **`apriel:latest`** je zauzeo drugo mjesto sa tačnošću **0.33** (10/30 tačnih odgovora, `stderr = 0.09`), takođe sa 0 praznih odgovora.
- **`glm-4.7-flash:latest`** i **`qwen3.5:9b`** su u svih 30 primjera vratili prazan odgovor (`""`), zbog čega im je tačnost **0.00**.

---

## 6. Analiza vremena izvršavanja i odnosa brzine i tačnosti

![Vrijeme evaluacije po modelu i benchmarku](../output/charts/time.png)

![Odnos brzine i tačnosti modela](../output/charts/accuracy_time.png)

Napomena za grafikone `accuracy.png` i `accuracy_time.png`: na Y-osi stoji oznaka `Accuracy (%)`, ali su prikazane vrijednosti u decimalnom zapisu od `0.0` do `0.9` (gdje `0.87` odgovara `87%`).

### 6.1. Trajanje evaluacije po modelu i zadatku

- **Ukupno najbrži modeli** kroz sva tri benchmarka bili su **`llama3:latest`** (734.96 s, prosjek 8.17 s po uzorku na nivou svih 90 zadataka) i **`apriel:latest`** (739.00 s, prosjek 8.21 s po uzorku).
- **Najsporiji modeli** bili su **`glm-4.7-flash:latest`** (1727.30 s ukupno) i **`qwen3.5:9b`** (1325.37 s ukupno).
- Na **`gsm8k`**, gdje modeli generišu opširnije korake rezonovanja, `glm-4.7-flash:latest` je trošio **46.00 s po uzorku** (1380.08 s ukupno), što je više od sedam puta sporije od `apriel:latest` (6.49 s/uzorak) i preko četiri puta sporije od `llama3:latest` (10.60 s/uzorak). Slično tome, `qwen3.5:9b` je trošio **28.58 s po uzorku** (857.40 s ukupno).
- Na **`drop`**, `apriel:latest` je bio najsporiji (423.76 s; 14.13 s/uzorak) jer je generisao duže tekstualne komentare o formatu ulaza, dok su `glm-4.7-flash:latest` (199.31 s) i `qwen3.5:9b` (331.42 s) trošili značajno vrijeme uprkos praznim izlazima.
- Na **`triviaqa`**, vremena su bila kratka i ujednačena za sve modele (između 3.98 s i 4.93 s po uzorku).

### 6.2. Balans brzine i tačnosti (Pareto pregled)

Na dijagramu raspršenja (`accuracy_time.png`) jasno se izdvajaju sljedeći profili:
1. **Najbolji balans brzine i tačnosti:** `llama3:latest` (`gsm8k`: 10.60 s/uzorak, tačnost 0.73; `triviaqa`: 3.98 s/uzorak, tačnost 0.60) i `apriel:latest` (`gsm8k`: 6.49 s/uzorak, tačnost 0.67).
2. **Maksimalna tačnost uz visoku cijenu vremena:** `glm-4.7-flash:latest` na `gsm8k` ostvaruje 0.87 tačnosti, ali uz izuzetno veliko kašnjenje (46.00 s/uzorak), što ga čini neefikasnim za scenarije osjetljive na latenciju.
3. **Neefikasan profil u ovoj postavci:** `qwen3.5:9b` na `gsm8k` ima visoku latenciju (28.58 s/uzorak), a nisku ukupnu tačnost (0.30) usljed velikog broja praznih odgovora.

---

## 7. Analiza praznih odgovora i kvalitativna analiza grešaka

![Broj praznih odgovora po modelu i benchmarku](../output/charts/empty_responses.png)

### 7.1. Problem praznih odgovora kod `glm-4.7-flash:latest` i `qwen3.5:9b`

Iz podataka u `samples.json` i grafikona `empty_responses.png` uočava se sistemski obrazac:
- **`apriel:latest`** i **`llama3:latest`** su imali **0 praznih odgovora** na svim benchmarkovima (ukupno 0/90 jedinstvenih uzoraka po modelu).
- **`glm-4.7-flash:latest`** je imao **2/30** praznih odgovora na `gsm8k` (u CSV-u 4 kroz oba filtera) i **30/30** praznih odgovora na `drop` i `triviaqa`.
- **`qwen3.5:9b`** je imao **21/30** praznih odgovora na `gsm8k` (u CSV-u 42 kroz oba filtera) i **30/30** praznih odgovora na `drop` i `triviaqa`.

Važno je uočiti da modeli tokom tih poziva nisu odmah vraćali grešku — naprotiv, evaluacija je trajala od 4.55 s do 28.58 s po uzorku. Na osnovu konfiguracije u `raw.json` (gdje se koristi `/v1/chat/completions`, `max_gen_toks: 2048`, a za `drop` i `triviaqa` važe kratke sekvence zaustavljanja `until: ['.']` odnosno `until: ['\n', '.', ',']`), najvjerovatnije objašnjenje je kombinacija dva faktora specifična za tzv. *reasoning* (thinking) modele:
1. Modeli troše budžet tokena na interno razmišljanje (`reasoning` polje u odgovoru API-ja), pa prije dostizanja konačnog `content` izlaza iscrpe `max_gen_toks` (posebno vidljivo kod `qwen3.5:9b` na `gsm8k`).
2. Kod zadataka sa ranim stop sekvencama (`.` ili `\n`), ili kada `/v1/chat/completions` endpoint odvaja polje razmišljanja od polja `content`, `lm-eval` čita samo `content`, koje ostaje prazan string `""`.

### 7.2. Kvalitativni obrasci grešaka kod modela bez praznih odgovora

- **Usklađenost sa formatom izlaza:** Na `drop` benchmarku `llama3:latest` razumije pasuse i pronalazi tačne činjenice, ali odgovara punim rečenicama (npr. *"According to the text, Chaz Schilens scored the first touchdown..."*), što rezultira rezultatom `EM = 0.00` i `F1 = 0.15`.
- **Osjetljivost na prompt / šablon podataka:** Na `drop` benchmarku `apriel:latest` je zbunjen few-shot strukturom ili poljima zaglavlja iz prompta, pa generiše metatekst o samom formatu (`"number,date,spans,worker_id,hit_id"`) umjesto konkretnog odgovora.
- **Pouzdanost kod `gsm8k`:** Oba modela bez praznih odgovora (`llama3:latest` i `apriel:latest`) značajno bolje prolaze pod `flexible-extract` nego pod `strict-match`, jer često ne stavljaju završnu oznaku `####`.

---

## 8. Metodološke napomene za obradu podataka u notebooku

Prilikom pregleda koda u `notebooks/01_evaluation.ipynb` i izvezenog `output/evaluations.csv` uočeno je nekoliko tehničkih detalja koje treba imati u vidu pri daljem radu i interpretaciji:

1. **Dvostruko brojanje za `gsm8k` u `extract_samples_info`:**
   U `samples.json` za `gsm8k` nalaze se zapisi za oba filtera (`strict-match` i `flexible-extract`, ukupno 60 zapisa za 30 pitanja). Pošto `extract_samples_info` prolazi kroz sve zapise bez filtriranja po `filter == "flexible-extract"`, kolone `Empty Responses` i `ExactMatch` u `evaluations.csv` (kao i grafikoni `empty_responses.png` i `exact_match.png`) prikazuju zbir oba filtera (npr. `ExactMatch = 52` za `glm-4.7-flash:latest` iako je `Samples = 30`, i `Empty Responses = 42` za `qwen3.5:9b`). Za buduće analize preporučuje se filtriranje na primarni filter prije brojanja.
2. **Provjera `if f1:` u `get_accuracy_stderr`:**
   U notebooku uslov `if f1:` preskače zaokruživanje kada je `f1 == 0.0` (jer je `0.0` falsy vrijednost u Pythonu), dok je za `apriel:latest` na `drop` vrijednost `0.003333` nakon `round(f1, 2)` svedena na `0.00`, pa su na grafikonu `f1.png` izjednačeni model bez praznih odgovora (`0.0033`) i modeli sa 30 praznih odgovora (`0.0000`).
3. **Oznaka Y-ose na grafikonima tačnosti:**
   Grafikoni `accuracy.png` i `accuracy_time.png` imaju oznaku `Accuracy (%)`, dok su vrijednosti na osi prikazane u proporciji (`0.0` do `0.87`), a ne u procentima (`0` do `100`).

---

## 9. Zaključak i preporuke

### Ukupna ocjena modela

- **`llama3:latest` (8.0B)** se pokazao kao **najsvestraniji i najpouzdaniji model** u ovom skupu testova. Ostvario je ukupno najkraće vrijeme izvršavanja (734.96 s), 0 praznih odgovora, najbolji rezultat na `triviaqa` (0.60), jedini smislen F1 rezultat na `drop` (0.15) i vrlo dobar rezultat na `gsm8k` (0.73).
- **`apriel:latest` (14.4B)** je drugi najstabilniji model sa 0 praznih odgovora i vremenom gotovo jednakim modelu `llama3:latest` (739.00 s), sa solidnim matematičkim rezonovanjem (`gsm8k`: 0.67) i umjerenim rezultatom na `triviaqa` (0.33), ali uz potpuni neuspjeh praćenja formata na `drop`.
- **`glm-4.7-flash:latest` (29.9B)** je **ubjedljivo najtačniji na matematičkim zadacima** (`gsm8k`: 0.87, uz 92.9% tačnosti na nepraznim odgovorima i potpuno poštovanje `####` formata), ali je znatno najsporiji (46.00 s po uzorku na `gsm8k`) i potpuno je otkazao na `drop` i `triviaqa` zbog 100% praznih odgovora.
- **`qwen3.5:9b` (9.7B)** je pokazao **izuzetan potencijal tačnosti kada uspije generisati konačan odgovor** (9/9, odnosno 100% tačnih među nepraznim odgovorima na `gsm8k`), ali ga je problem praznih odgovora (21/30 na `gsm8k`, 30/30 na `drop` i `triviaqa`) učinio neupotrebljivim u postojećoj konfiguraciji poziva.

### Preporuke za naredne korake

1. **Riješiti problem praznih odgovora kod reasoning modela (`glm-4.7-flash:latest` i `qwen3.5:9b`):**
   Provjeriti kako Ollama i `lm-eval` (`local-chat-completions`) obrađuju polje `reasoning` / `thinking`, isključiti ili ograničiti *thinking* mod za kratke QA zadatke (`drop`, `triviaqa`), ili povećati `max_gen_toks` na `gsm8k` kako tokeni za razmišljanje ne bi iscrpili budžet prije ispisa konačnog odgovora.
2. **Prilagoditi formatiranje odgovora na `drop` benchmarku:**
   Dodati jasne sistemske instrukcije za kratak izlaz bez uvodnih rečenica kako modeli poput `llama3:latest` ne bi gubili `EM` bodove zbog opširnog odgovaranja.
3. **Ispraviti agregaciju po filterima u notebooku:**
   U `extract_samples_info` filtrirati uzorke prema aktivnom filteru zadatka (npr. `flexible-extract` za `gsm8k`) kako bi kolone `ExactMatch` i `Empty Responses` u `evaluations.csv` bile strogo usklađene sa kolonom `Samples = 30`.
4. **Proširiti evaluaciju na veći uzorak:**
   Pošto je na `limit = 30` standardna greška za `gsm8k` i `triviaqa` relativno visoka (`0.06` do `0.09`), za statistički pouzdanije poređenje modela preporučuje se povećanje broja uzoraka (npr. na 100 ili više po benchmarku) nakon otklanjanja tehničkih problema sa praznim odgovorima.
