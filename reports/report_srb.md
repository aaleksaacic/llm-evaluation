# Evaluacija velikih jezičkih modela

[English version](report_eng.md)

Poređenje četiri velika jezička modela na benchmark skupovima DROP, CoQA i TriviaQA, pomoću biblioteke `lm-evaluation-harness`.

## Sadržaj

1. [Uvod](#1-uvod)
2. [Benchmark skupovi zadataka](#2-benchmark-skupovi-zadataka)
3. [Evaluirani modeli](#3-evaluirani-modeli)
4. [Metodologija](#4-metodologija)
5. [Rezultati](#5-rezultati)
6. [Ograničenja](#6-ograničenja)
7. [Zaključak](#7-zaključak)

## 1. Uvod

Sa porastom broja dostupnih velikih jezičkih modela javlja se potreba za njihovim objektivnim poređenjem. Kvalitet modela ne može se pouzdano procijeniti na osnovu pojedinačnih primjera, već su potrebni standardizovani skupovi podataka i metrike.

Cilj zadatka je evaluacija i poređenje odabranih modela. Evaluacija je sprovedena bibliotekom `lm-evaluation-harness`, a za organizaciju eksperimenta, obradu i vizuelizaciju rezultata razvijena je Python aplikacija.

## 2. Benchmark skupovi zadataka

Benchmark je standardizovan skup zadataka sa unaprijed određenim načinom ocjenjivanja. Svi modeli dobijaju ista pitanja i boduju se po istim pravilima. Služi za poređenje modela, praćenje napretka, otkrivanje slabosti i izbor modela za konkretnu primjenu.

Proces kreiranja benchmarka:

1. Definiše se šta se mjeri (npr. matematičko zaključivanje, programiranje, činjenična tačnost).
2. Pišu se i prikupljaju zadaci.
3. Određuju se tačna rješenja ili kriteriji, a drugi ljudi ih provjeravaju kako bi se uklonila nejasna i pogrešna pitanja.
4. Bira se metrika koja ocjenjuje tačnost.
5. Testira se nekoliko modela, da se vidi da li je benchmark dovoljno težak i da li razlikuje bolje modele od lošijih.

### DROP

DROP (Discrete Reasoning Over Paragraphs) ispituje razumijevanje teksta na engleskom jeziku. Pitanja se odnose na pasuse sa Vikipedije, najčešće izvještaje sa utakmica američkog fudbala i istorijske tekstove. Odgovor se često ne može prepisati iz teksta: model mora pronaći više podataka i nad njima izvršiti operacije kao što su sabiranje, oduzimanje, brojanje, poređenje ili sortiranje.

### CoQA

CoQA (Conversational Question Answering) provjerava razumijevanje teksta kroz razgovor. Pitanja su međusobno povezana, pa model mora pratiti prethodni tok razgovora. Odgovori su obično kratki.

### TriviaQA

TriviaQA provjerava razumijevanje teksta i opšte znanje. Kod evaluacije LLM-ova često se koristi bez konteksta: model ne dobija dokumente, već odgovara iz znanja stečenog tokom treniranja.

### Metrike

| Metrika | Opis | Benchmark |
|---|---|---|
| Exact Match (EM) | Udio odgovora koji se nakon normalizacije potpuno poklapaju sa referentnim (kod TriviaQA i sa prihvaćenim aliasima) | DROP, CoQA, TriviaQA |
| F1 | Priznaje i djelimično poklapanje tokena | DROP, CoQA |
| Standardna greška | Procjena nesigurnosti rezultata | DROP, CoQA, TriviaQA |

## 3. Evaluirani modeli

| Model | Familija | Format | Broj parametara | Kvantizacija |
|---|---|---|---:|---|
| apriel:latest | llama | gguf | 14.4B | Q4_K_M |
| glm-4.7-flash:latest | glm4moelite | gguf | 29.9B | Q4_K_M |
| llama3:latest | llama | gguf | 8.0B | Q4_0 |
| qwen3.5:9b | qwen35 | gguf | 9.7B | Q4_K_M |

## 4. Metodologija

Četiri modela evaluirana su na tri benchmarka, ukupno 12 evaluacija.

### Alati

- `lm-evaluation-harness` (`lm_eval.simple_evaluate`) za evaluaciju
- `local-chat-completions` interfejs za komunikaciju sa modelima putem udaljenog Chat Completions API-ja
- Pandas za obradu rezultata
- Matplotlib i Seaborn za grafički prikaz
- JSON za čuvanje sirovih i obrađenih rezultata

### Parametri

| Parametar | Vrijednost |
|---|---|
| `limit` | 50 |
| `num_fewshot` | 5 (CoQA: 0) |
| `max_gen_toks` | 2048 |
| `num_concurrent` | 1 |
| `apply_chat_templates` | True |
| `log_samples` | True |

Za CoQA je korišćeno `num_fewshot = 0`, jer se sa vrijednošću 5 javlja greška u korišćenoj biblioteci.

### Obrada i čuvanje rezultata

Sirovi JSON rezultati parsiraju se u dvije datoteke:

- `evaluation.json`: zbirni podaci o izvršavanju (model i njegove karakteristike, naziv i verzija benchmarka, `num_fewshot`, broj zadataka, ukupno i prosječno vrijeme, metrike)
- `samples.json`: pojedinačni zadaci (identifikator i podaci o ulazu, tekst pitanja i kontekst, referentni odgovor, odgovor modela, metrike)

## 5. Rezultati

### Zbirna tabela

| Model | Benchmark | Fewshot | Samples | Runtime | Time Per Sample | Exact Match | Stderr | F1 | Empty Responses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| apriel:latest | coqa | 0 | 50 | 373.49 | 7.47 | 0.66 | 0.06 | 0.77 | 0 |
| apriel:latest | drop | 5 | 50 | 117.86 | 2.36 | 0.0 | 0.0 | 0.0 | 0 |
| apriel:latest | triviaqa | 5 | 50 | 51.37 | 1.03 | 0.34 | 0.07 | - | 0 |
| glm-4.7-flash:latest | coqa | 0 | 50 | 716.56 | 14.33 | 0.64 | 0.06 | 0.77 | 2 |
| glm-4.7-flash:latest | drop | 5 | 50 | 148.9 | 2.98 | 0.0 | 0.0 | 0.0 | 50 |
| glm-4.7-flash:latest | triviaqa | 5 | 50 | 110.3 | 2.21 | 0.0 | 0.0 | - | 50 |
| llama3:latest | coqa | 0 | 50 | 157.65 | 3.15 | 0.13 | 0.05 | 0.26 | 0 |
| llama3:latest | drop | 5 | 50 | 115.08 | 2.3 | 0.02 | 0.02 | 0.14 | 0 |
| llama3:latest | triviaqa | 5 | 50 | 51.29 | 1.03 | 0.54 | 0.07 | - | 0 |
| qwen3.5:9b | coqa | 0 | 50 | 539.39 | 10.79 | 0.52 | 0.07 | 0.59 | 16 |
| qwen3.5:9b | drop | 5 | 50 | 73.48 | 1.47 | 0.0 | 0.0 | 0.0 | 50 |
| qwen3.5:9b | triviaqa | 5 | 50 | 53.55 | 1.07 | 0.0 | 0.0 | - | 50 |

Runtime i Time Per Sample izraženi su u sekundama. Stderr je standardna greška za Exact Match. Oznaka "-" znači da se metrika ne koristi.

### Prazni odgovori

Prazne odgovore daju samo `glm-4.7-flash` i `qwen3.5:9b`. Na DROP i TriviaQA oba modela imaju 50 praznih odgovora od 50. Na CoQA `glm-4.7-flash` ima 2, a `qwen3.5:9b` 16 praznih odgovora. Modeli `apriel` i `llama3` nemaju praznih odgovora.

Zbog toga rezultati 0.00 za ova dva modela na DROP i TriviaQA ne pokazuju njihovo stvarno znanje. Mogući uzrok je način na koji API vraća odgovore modela sa "razmišljanjem" ili prekid generisanja na stop sekvenci, što bi trebalo provjeriti u sirovim logovima.

![Broj praznih odgovora po modelu i benchmarku](../output/charts/empty_responses.png)

### Exact Match

Na CoQA najbolji je `apriel` (0.66), zatim `glm` (0.64) i `qwen` (0.52), dok je `llama3` znatno slabija (0.13). Na TriviaQA vodi `llama3` (0.54) ispred `apriel` (0.34). Na DROP su rezultati skoro nula, samo `llama3` postiže 0.02.

![Exact Match po modelu i benchmarku](../output/charts/exactmatch.png)

### F1

Na CoQA `apriel` i `glm` imaju po 0.77, `qwen` 0.59, a `llama3` 0.26. Na DROP jedino `llama3` ima rezultat veći od nule (0.14). Njen F1 je tu mnogo veći od Exact Match-a, pa dio odgovora djelimično pogađa tačno rješenje. TriviaQA ne koristi F1 metriku.

![F1 rezultat na DROP i CoQA](../output/charts/f1.png)

### Vrijeme evaluacije

CoQA traje najduže: `glm` oko 717 s, `qwen` 540 s, `apriel` 373 s, `llama3` 158 s. Na DROP vremena su od oko 73 s (`qwen`) do 149 s (`glm`). Na TriviaQA tri modela trebaju oko 50 s, a `glm` oko 110 s.

Kratko vrijeme ne znači uvijek dobar model: `qwen` je najbrži na DROP, ali tamo nije dao nijedan odgovor.

![Vrijeme evaluacije po modelu i benchmarku](../output/charts/time.png)

### Odnos brzine i tačnosti

![Odnos vremena po uzorku i Exact Match rezultata](../output/charts/exactmatch_time.png)

## 6. Ograničenja

- Uzorak od 50 primjera po benchmarku je mali. Male razlike, npr. 0.66 i 0.64 na CoQA uz standardnu grešku 0.06, ne dokazuju da je jedan model bolji.
- CoQA je pokrenut bez primjera u kontekstu, pa se uslovi razlikuju od ostala dva benchmarka.
- Prazni odgovori onemogućavaju poređenje svih modela na DROP i TriviaQA.

## 7. Zaključak

Nijedan model nije najbolji na svim testovima. Na CoQA je najbolji izbor `apriel`, jer ima najveći Exact Match, dijeli najveći F1 i brži je od `glm` i `qwen` modela. Na TriviaQA najbolja je `llama3`, sa Exact Match rezultatom 0.54 i oko 1 sekundom po uzorku. Na DROP nijedan model nije dao upotrebljiv rezultat.
