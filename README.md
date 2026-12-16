# CV Extractor

CV Extractor turns a PDF, DOCX, or TXT résumé into structured JSON on your computer. Use the local web interface to review a candidate’s details, the command line to process a file, or the HTTP API to connect a website backend.

The extractor reads the document’s text, runs [Qwen2.5-0.5B Resume Parser](https://huggingface.co/thrinath25/qwen2.5-0.5b-resume-parser) locally, and maps the model’s response to a versioned schema. It extracts contact details, profile links, work history, education, skills, languages, projects, certifications, and awards.

**No API key is required.** Once the dependencies and model are installed, extraction works offline.

[Quick start](#quick-start) · [GPU installation](#gpu-installation) · [Command line](#command-line) · [HTTP API](#local-http-api) · [Output schema](#output-schema) · [Raw Qwen output](#what-qwen-returns) · [Troubleshooting](#troubleshooting)

## Requirements

| Component | Requirement |
| --- | --- |
| Python | Python 3.12 or newer with `pip` and `venv`. The commands below use Python 3.12. |
| Hardware | CPU inference is the default. GPU acceleration is optional and requires a compatible driver and runtime. |
| Storage | 531 MB for the default Q8 model or 398 MB for Q4, plus space for Python packages. The tested Windows CPU environment used another 186 MB. |
| Memory | The server’s peak working set was about 790 MiB on Windows 11 with Q8, CPU inference, and the built-in sample. Actual usage varies by document and runtime. |
| Input | One unlocked file up to 20 MiB. PDF and DOCX files need readable text. TXT files can use UTF-8 or UTF-16 with a byte-order mark. |

## Quick start

### 1. Get the project

```sh
git clone https://github.com/Mo-HOPE/CV_Extracotr.git cv-extractor
cd cv-extractor
```

If you downloaded the repository as a ZIP, extract it and open a terminal in the folder containing `pyproject.toml`.

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, replace `python` with `.\.venv\Scripts\python.exe` in the remaining commands.

**Linux or macOS**

```sh
python3.12 -m venv .venv
. .venv/bin/activate
```

### 3. Install the app

The following command installs the web interface and CPU inference together. For GPU acceleration, use the [GPU installation](#gpu-installation) instead.

```sh
python -m pip install ".[inference,web]" --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

### 4. Download the model and start the website

```sh
python -m cv_extractor download
python -m cv_extractor web
```

1. Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.
2. Select **Try a sample CV**, then **Extract fields**. Look for **Robin Sample** and **robin@example.org** in the result.
3. Switch between **Fields** and **JSON** to review the result. Select **Download JSON** to save it.

Press `Ctrl+C` in the terminal to stop the server. To start it again, return to the project folder, activate the same environment, and run `python -m cv_extractor web`. You only need to download the model once.

## GPU installation

For a Vulkan-capable GPU on Windows or Linux, run these commands in a fresh virtual environment after step 2.

```sh
python -m pip install ".[inference,web]" --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan
python -m cv_extractor devices
```

If `gpu_offload` is `true`, continue with [step 4](#4-download-the-model-and-start-the-website). Select **GPU** and click **Load model** to check that the model loads on your hardware. For CUDA, Metal, or platforms without a matching wheel, follow the [llama-cpp-python installation guide](https://github.com/abetlen/llama-cpp-python#installation) to install a compatible build first, then run `python -m pip install ".[inference,web]"`.

The website loads the model on the first extraction unless you preload it. It keeps one model in memory across requests and caches the shared prompt instructions when supported. Each extraction clears the candidate’s context. Select **Unload** to release the model and cache.

## Command line

Run commands from the project folder. Replace the example file paths with your own.

```sh
python -m cv_extractor run "data/resume.pdf"
python -m cv_extractor run "data/resume.docx" --device gpu
python -m cv_extractor run "data/resume.txt" --include-evidence
```

By default, `run` prints the [standardized result](#output-schema) to stdout. Use `--raw` to inspect [Qwen’s original JSON](#what-qwen-returns) or `--include-evidence` to include field origins.

The downloader stores weights in `./models/` and verifies their size and SHA-256 against the [pinned checkpoint details](src/cv_extractor/model/checkpoints.py). To use the smaller model, run `python -m cv_extractor download --quant q4` and pass `--quant q4` to `web`, `run`, or `evaluate`. Use `--model-dir PATH` consistently if you store weights elsewhere.

## Local HTTP API

Start the website with `python -m cv_extractor web`. From a backend on the same computer, send the original file bytes to `POST /api/extract`. Set `X-CV-Format` to `pdf`, `docx`, or `txt` and `X-CV-Device` to `cpu` or `gpu`.

```sh
curl -H "Content-Type: application/octet-stream" -H "X-CV-Format: pdf" -H "X-CV-Device: cpu" --data-binary "@data/resume.pdf" http://127.0.0.1:8000/api/extract
```

In Windows PowerShell, use `curl.exe`. The server processes one CV at a time and returns HTTP 409 if the model is busy. Use `GET /api/model` to check the loaded device and cached token count.

## Output schema

The website’s **JSON** tab, `POST /api/extract`, and the default `run` command return the same [versioned result](src/cv_extractor/schemas/extraction_result.py). For an integration, read `metadata.status` first, then use `extracted_data` for the candidate’s details. For example, the first email is at `extracted_data.personal_info.emails[0]` when the list is populated.

| Top-level field | Type | Contents |
| --- | --- | --- |
| `schema_version` | String | Response format version, currently `1.0.0`. |
| `extracted_data` | Object | Candidate details, work history, education, skills, and other [CV sections](src/cv_extractor/schemas/cv_data.py). |
| `calculated_data` | Object | Reserved for derived values such as total experience in months. The current extractor leaves these totals unset. |
| `document_analysis` | Object | File type, byte size, word count, PDF page count, and scan and OCR flags. |
| `metadata` | Object | Status, model, quantization, device, elapsed time in milliseconds, and warnings. |
| `evidence` | Optional object | Field paths and their sources. The CLI adds this with `--include-evidence`. A `null` verification flag means the field has not been checked. |

### Example response

These examples come from one CPU run of Q8 on **Try a sample CV**. The sample contains two jobs, two skills, and no phone number. Missing scalar values appear as `null` and empty lists as `[]`. Timing and model predictions can vary.

<details>
<summary>Full JSON returned by the website, API, and CLI</summary>

```json
{
  "schema_version": "1.0.0",
  "extracted_data": {
    "personal_info": {
      "full_name": "Robin Sample",
      "professional_title": null,
      "emails": ["robin@example.org"],
      "phones": [],
      "address": null
    },
    "social_links": {
      "linkedin": null,
      "github": null,
      "portfolio": null,
      "other": []
    },
    "professional_summary": null,
    "experience": [
      {
        "start_date": "2023",
        "end_date": null,
        "is_current": true,
        "company": "Example Labs",
        "position": "Data Engineer",
        "employment_type": null,
        "work_mode": null,
        "location": null,
        "description": null,
        "responsibilities": [],
        "technologies": []
      },
      {
        "start_date": "2020",
        "end_date": "2022",
        "is_current": false,
        "company": "Example Works",
        "position": "Analyst",
        "employment_type": null,
        "work_mode": null,
        "location": null,
        "description": null,
        "responsibilities": [],
        "technologies": []
      }
    ],
    "education": [],
    "skills": [
      { "name": "Python", "category": null, "proficiency": null },
      { "name": "SQL", "category": null, "proficiency": null }
    ],
    "languages": [],
    "projects": [],
    "certifications": [],
    "courses": [],
    "awards": [],
    "volunteering": [],
    "publications": [],
    "interests": [],
    "additional_sections": []
  },
  "calculated_data": {
    "total_experience_months": null,
    "current_positions": [],
    "total_companies": null,
    "total_projects": null,
    "total_certifications": null
  },
  "document_analysis": {
    "file_type": "txt",
    "file_size_bytes": 145,
    "page_count": null,
    "word_count": 24,
    "detected_languages": [],
    "is_scanned": false,
    "ocr_used": false,
    "formatting": null
  },
  "metadata": {
    "status": "success",
    "model": "qwen2.5-0.5b-resume-parser",
    "quantization": "Q8_0",
    "device": "cpu",
    "processing_time_ms": 26435,
    "warnings": []
  }
}
```

</details>

### What Qwen returns

Run `python -m cv_extractor run "data/resume.pdf" --raw` to inspect the model’s JSON before validation and mapping. In the sample, Qwen calls the role `title` and reports `"end_date": "Present"`. The public response uses `position`, sets `end_date` to `null`, and keeps `is_current` set to `true`. Check `is_current` to distinguish an ongoing job from one with an unknown end date.

<details>
<summary>Full raw Qwen JSON for the same CV</summary>

```json
{
  "full_name": "Robin Sample",
  "email": "robin@example.org",
  "phone": null,
  "location": {
    "city": null,
    "state": null,
    "country": null
  },
  "links": [],
  "summary": null,
  "skills": ["Python", "SQL"],
  "experience": [
    {
      "company": "Example Labs",
      "title": "Data Engineer",
      "location": null,
      "start_date": "2023",
      "end_date": "Present",
      "is_current": true,
      "description": null,
      "highlights": []
    },
    {
      "company": "Example Works",
      "title": "Analyst",
      "location": null,
      "start_date": "2020",
      "end_date": "2022",
      "is_current": false,
      "description": null,
      "highlights": []
    }
  ],
  "education": [],
  "certifications": [],
  "awards_achievements": [],
  "projects": [],
  "spoken_languages": []
}
```

</details>

The [mapper](src/cv_extractor/model/mapper.py) converts the [model fields](src/cv_extractor/model/output.py) into the following paths under `extracted_data`. The notation `[]` identifies an array.

| Raw Qwen field | Public field or fields |
| --- | --- |
| `full_name`, `email`, `phone` | `personal_info.full_name`, `personal_info.emails[]`, `personal_info.phones[]` |
| `location` | `personal_info.address` with `city`, `region` (from `state`), and `country` |
| `links[]` | `social_links.linkedin`, `social_links.github`, or `social_links.other[].url` |
| `summary` | `professional_summary` |
| `experience[]` | `experience[]` with `company`, `position`, `location`, `start_date`, `end_date`, `is_current`, `description`, and `responsibilities[]` (from `highlights`) |
| `education[]` | `education[]` with `institution`, `degree`, `field_of_study`, dates, and a numeric `gpa` or written `grade` |
| `skills[]`, `spoken_languages[]` | `skills[].name`, `languages[].name` |
| `projects[]` | `projects[]` with `name`, `description`, `technologies[]`, and `links[].url` |
| `certifications[]` | `certifications[]` with `name`, `issuer`, and `issue_date` |
| `awards_achievements[]` | `awards[]` with `name`, `issuer`, `date`, and `description` |

The public schema also includes fields this model does not supply, such as `personal_info.professional_title`, `experience[].work_mode`, and `skills[].proficiency`. They remain empty. To inspect every nested field, type, and constraint, export the JSON Schema without loading the model.

```sh
python -m cv_extractor schema --output extraction-result.schema.json
```

### Status and warnings

Check `metadata.status` even when the API returns HTTP 200.

| Status | What to do |
| --- | --- |
| `success` | Review extracted facts against the original CV before using them. |
| `partial` | Inspect `metadata.warnings` for omitted pages, uncertain fields, or other issues. |
| `failed` | Check the warnings before retrying. The CLI returns a nonzero exit code. |

**OCR is unavailable.** Image-only pages can trigger `OCR_REQUIRED`. A mixed PDF can return a partial result from readable pages. Complex column layouts can affect reading order, and Arabic or mixed-language extraction may be unreliable.

## Privacy

The web server listens on `127.0.0.1` and has no authentication. Keep it private. It processes uploads in memory. Downloaded JSON, clipboard copies, and terminal output can contain personal information. Keep local CVs and results under the Git-ignored `data/` directory.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `No module named cv_extractor` | Activate the environment used in step 3. On Windows, try `.\.venv\Scripts\python.exe -m cv_extractor web`. |
| Missing or invalid weights | Run `python -m cv_extractor download` again with the same `--quant` and `--model-dir` options. |
| Port 8000 is busy | Run `python -m cv_extractor web --port 8001` and open [http://127.0.0.1:8001](http://127.0.0.1:8001). |

## Development

Run the automated tests without model weights or GPU hardware.

```sh
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

With the model installed, `python -m cv_extractor evaluate --device cpu` runs a separate smoke test on synthetic English, Arabic, and mixed-language CVs.

## License

The project code uses the [MIT License](LICENSE). The separately downloaded [Qwen resume parser](https://huggingface.co/thrinath25/qwen2.5-0.5b-resume-parser) is licensed under Apache 2.0.
