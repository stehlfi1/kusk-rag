# Smlouvy RAG

Aplikace, ktere se zeptate otazku a ona najde odpoved v 10 smlouvach z e-ZAK Stredoceskeho kraje.

Jak to funguje: aplikace si precte vsechny PDF, rozseká je na kousky, ulozi do vektorove databaze.
Kdyz se zeptate, najde nejrelevatnejsi kousky a posle je jazykovemu modelu, ktery z nich sestavi odpoved.
Ke kazde odpovedi priloží odkaz na zdrojovy dokument a cislo stranky.

## Jak to spustit

### 1. Nastavte API klic

```bash
cp .env.example .env
```

Otevrte `.env` a vyplnte `GROQ_API_KEY` (zdarma na [console.groq.com](https://console.groq.com)).

### 2. Spustte aplikaci

```bash
docker compose up --build
```

To je vse. Docker automaticky:
1. Nainstaluje vsechny zavislosti (pres UV package manager)
2. Naindexuje 10 smluv ze slozky `data/` (indexace se spousti automaticky pri startu)
3. Spusti webovy server na **http://localhost:8000**

Neni treba nic instalovat rucne — vsechno bezi v kontejnerech.

### 3. Zeptejte se

Bud otevrete **http://localhost:8000** v prohlizeci (webovy dashboard), nebo pouzijte `curl`:

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Kdo je zadavatelem zakazky na interaktivni panely?"}'
```

### Priklad odpovedi

```json
{
  "answer": "Zadavatelem je Stredni prumyslova skola stavebni a Obchodni akademie, Kladno.",
  "sources": [
    {
      "filename": "01_vyzva_interaktivni_panely.pdf",
      "page_number": 1,
      "text_preview": "VYZVA K PODANI NABIDEK A ZADAVACI DOKUMENTACE..."
    }
  ],
  "duration_ms": 1234
}
```

## Priklady dotazu a ocekavanych odpovedi

| Dotaz | Ocekavana odpoved (souhrn) | Zdrojovy dokument |
|-------|---------------------------|-------------------|
| Kdo je zadavatelem zakazky na interaktivni panely? | Stredni prumyslova skola stavebni a Obchodni akademie, Kladno | `01_vyzva_interaktivni_panely.pdf` |
| Co je predmetem kupni smlouvy na vybaveni skolni kuchyne? | Dodavka konvektomatu a dalsiho kuchynskeho vybaveni | `04_vybaveni_skolni_kuchyne.pdf` |
| Jake plavidlo se porizuje pro zachrannou sluzbu? | Zachranne plavidlo pro Zachrannou sluzbu Stredoceskeho kraje | `05_plavidlo_zachranne_sluzby.pdf` |
| Co zahrnuje servis vozoveho parku? | Servisni sluzby, opravy a udrzba vozidel | `08_servis_vozoveho_parku.pdf` |

Kompletni sada 10 dotazu je v `tests/test_questions.json`.

## Testovani kvality odpovedi

Otestujte vsech 10 dotazu proti bezicimu serveru:

```bash
# Pri bezicim serveru (docker compose up)
python test_quality.py
```

Skript posle kazdy dotaz na API, zkontroluje jestli zdroj odpovida spravnemu dokumentu a vypise vysledek. Klicova slova jsou informativni (LLM odpovida pokazde trochu jinak).

## Testy

```bash
# Rychle testy (indexing, retrieval, validace) — bez LLM
docker compose --profile test run --rm test

# Vsechny testy vcetne LLM
docker compose --profile test run --rm test -- --run-slow
```

Integracni testy — realna PDF, realne ChromaDB, realny LLM. Zadne mocky.

## API

| Endpoint | Metoda | Popis |
|----------|--------|-------|
| `/` | GET | Webovy dashboard |
| `/api/ask` | POST | Polozi otazku, vrati odpoved + zdroje |
| `/api/index` | POST | Spusti indexovani z `data/` |
| `/api/documents` | GET | Seznam naindexovanych dokumentu |
| `/api/logs` | GET | Historie dotazu |
| `/api/status` | GET | Stav indexovani |
| `/api/events` | GET | SSE stream pro real-time aktualizace |

## Architektura

```
PDF soubory (data/)
  |  PyMuPDF (extrakce textu)
  v
LlamaIndex Documents
  |  SentenceSplitter (rozdeleni na kousky)
  |  HuggingFaceEmbedding (multilingual-e5-large)
  v
ChromaDB (vektorova databaze)
  |  VectorStoreIndex.as_query_engine()
  |  LLM (Groq / Gemini / Anthropic / OpenAI)
  v
JSON odpoved + zdroje
```

### Soubory

| Soubor | Co dela |
|--------|---------|
| `documents/indexer.py` | Cte PDF, dela z nich kousky, uklada do ChromaDB |
| `documents/rag.py` | Vyhledava relevatni kousky a pta se LLM |
| `documents/views.py` | REST API endpointy |
| `documents/models.py` | Django modely (Document, QueryLog, IndexRun) |
| `documents/events.py` | Emituje udalosti pro real-time dashboard |
| `documents/sse.py` | Server-Sent Events endpoint |
| `config/settings.py` | Konfigurace (LLM provider, chunking, embedding) |
| `test_quality.py` | Skript pro testovani kvality odpovedi |
| `tests/test_questions.json` | 10 testovacich dotazu s ocekávanými odpovedi |

### Pouzite technologie a modely

| Technologie | Ucel |
|-------------|------|
| **LlamaIndex** | RAG framework (chunking, retrieval, query engine) |
| **ChromaDB** | Vektorova databaze pro embeddingy |
| **PyMuPDF** | Extrakce textu z PDF |
| **HuggingFace `intfloat/multilingual-e5-large`** | Embedding model (vicejazycny, 1024 dim) |
| **Groq `llama-3.3-70b-versatile`** | LLM pro generovani odpovedi (default) |
| **Django 5.1** | REST API + webovy dashboard |
| **Docker** | Kontejnerizace — cela aplikace bezi v kontejnerech, neni treba nic instalovat na hostitelsky pocitac |
| **UV** | Python package manager — rychlejsi nahrada za pip, spravuje zavislosti z `pyproject.toml` |

### LLM provider

Aplikace podporuje vice LLM provideru. Prepnuti v `.env`:

| Provider | `LLM_PROVIDER` | `LLM_MODEL` | Cena |
|----------|----------------|-------------|------|
| Groq (default) | `groq` | `llama-3.3-70b-versatile` | Zdarma |
| Google Gemini | `gemini` | `models/gemini-2.5-flash` | Zdarma (250 req/den) |
| Anthropic | `anthropic` | `claude-haiku-4-5-20251001` | Placene |
| OpenAI | `openai` | `gpt-4o-mini` | Placene |

## Dokumenty

10 smluv z E-ZAK Stredoceskeho kraje ve slozce `data/`:

| Soubor | Predmet |
|--------|---------|
| `01_vyzva_interaktivni_panely.pdf` | Nakup interaktivnich panelu pro skolu |
| `02_revitalizace_zahrady.pdf` | Revitalizace skolni zahrady |
| `03_ict_roboticke_pomucky.pdf` | ICT a roboticke pomucky |
| `04_vybaveni_skolni_kuchyne.pdf` | Vybaveni skolni kuchyne |
| `05_plavidlo_zachranne_sluzby.pdf` | Plavidlo pro zachrannou sluzbu |
| `06_havarijni_oprava_hriste.pdf` | Oprava sportovniho hriste |
| `07_it_technika_oa_beroun.pdf` | IT technika pro OA Beroun |
| `08_servis_vozoveho_parku.pdf` | Servis vozoveho parku |
| `09_nakup_hardware.pdf` | Nakup hardware |
| `10_uzitkova_vozidla.pdf` | Porizeni uzitkovych vozidel |

## Vyvoj

Pre-commit hooky (ruff, black, isort, bandit) se spusti automaticky pred kazdym commitem:

```bash
pip install pre-commit
pre-commit install
```

Konfigurace je v `.pre-commit-config.yaml`.

## Log dotazu

Vsechny dotazy a odpovedi se automaticky ukladaji:
- **Databaze**: tabulka `QueryLog` (pristupna pres `/api/logs`)
- **JSON soubor**: `logs/queries.json`
