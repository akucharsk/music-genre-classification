# Music Genre Classification

Streamlit app for classifying the genre of an audio clip.

## Dataset

We use [GTZAN Dataset - Music Genre Classification](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)
from Kaggle: 1000 audio tracks, 30 seconds each, evenly split across 10 genres (blues, classical,
country, disco, hiphop, jazz, metal, pop, reggae, rock). The raw data is not stored in the repository
(`data/` and `models/` are git-ignored), download it from Kaggle and place it in `data/`.

## Milestones

- [x] 1. Dataset selection and repository setup (uv, ruff, mypy strict, pytest, pre-commit, CI, Dependabot)
- [x] 2. Preprocessing
- [x] 3. Model training
- [x] 4. App prototype
- [ ] 5. Deployment

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pre-commit install
```

## Run

```sh
uv run music-genre-classification
# or
uv run streamlit run src/music_genre_classification/ui/app.py
```

## Jamendo

The Jamendo tabs use the [Jamendo API](https://developer.jamendo.com/v3.0/docs).
Create an application at [devportal.jamendo.com](https://devportal.jamendo.com/) and set
`JAMENDO_CLIENT_ID` in the environment or in `.streamlit/secrets.toml` (git-ignored):

```sh
JAMENDO_CLIENT_ID=your_client_id uv run music-genre-classification
```

`.streamlit/secrets.toml`:

```toml
JAMENDO_CLIENT_ID = "your_client_id"
JAMENDO_CLIENT_SECRET = "your_client_secret"        # optional, enables "Log in with Jamendo"
JAMENDO_REDIRECT_URI = "http://localhost:8501/"     # optional, see below
```

With only a client id the app offers:

- **Jamendo tracks**: search with genre, vocals, tempo, duration, and other filters.
- **Jamendo albums**: search albums by name and artist, open one to list its tracks.
- **Similar tracks** on every track, from Jamendo's tag-based similarity.

Every track can be played, sent to analysis, and downloaded when the artist allows it.

**Send to analysis** on a track fetches its stream in the chosen audio format and loads it into the
Upload tab in place of any uploaded file, where it is played and analyzed exactly like an upload.
This works even when the artist disallows downloads. The button then turns into **Open in the
Upload tab**, which switches there. Uploading a new file replaces the sent track. An analysis stays
on the page, also across tab switches, until other audio takes its place.

### Logging in

Jamendo supports OAuth2 (authorization code grant, `music` scope). Add `JAMENDO_CLIENT_SECRET` and
the sidebar shows **Log in with Jamendo**. In the developer portal, set the application's redirect
URL to the address of the app, e.g. `http://localhost:8501/`. `JAMENDO_REDIRECT_URI` is only needed
when the app should send a different redirect URL; Jamendo requires it to be on the same domain
as the registered one.

The login opens in a new tab, because hosted Streamlit apps run inside a frame and Jamendo's
login page refuses to load in one. When the login finishes, the tab that opened it reloads
logged in and the login tab closes itself.

Logged-in users get a **My Jamendo** tab:

- **For you**: tracks similar to the ones they recently favorited or liked.
- **Favorites**: their favorited and liked tracks.
- **Artists**: the artists they follow and those artists' newest tracks.
- **Albums** and **Playlists**: their saved albums and their playlists, with tracks.

The track search also gets an **Only artists I follow** filter. Tracks offer **Save to Jamendo**
(favorite, like, follow the artist) and albums offer **Save to my albums**. These write calls need
Jamendo's "Read & Write" API plan. New applications start on "read only" and Jamendo has to
approve the change. While Jamendo refuses writes from the client id, the app says so and points
at the developer portal.

Tokens stay on the server. The browser only gets a random login id in a `jamendo_login` cookie
(30 days, `SameSite=Lax`, `Secure` over https), so reloading the page or opening a new tab keeps
the user logged in. Logins live in the server's memory: restarting the app logs everyone out, and
logging out in one tab ends the login in all of them. Access tokens last two hours and are
refreshed automatically. The OAuth `state` is signed with the client secret and expires after ten
minutes.

## Preprocessing

Download GTZAN from Kaggle and unpack the `genres_original` folder to `data/genres_original`, then run:

```sh
uv run python -m music_genre_classification.dataset.preprocessing
```

Each 30 s track is split into 10 segments and converted to 13 MFCC coefficients per frame. The result
is written to `data/data.json` (git-ignored). Unreadable files (GTZAN has one corrupt jazz track) are
skipped with a warning.

## Training

After preprocessing, train one of the classifiers on `data/data.json`. The validation accuracy and a
per-genre report are printed and the model is saved to `models/` (git-ignored):

```sh
make train-svm           # SVM on PCA-reduced MFCCs
make train-cnn           # convolutional network
make train-transformer   # Transformer encoder
uv run python -m music_genre_classification.training.train --model cnn --epochs 50   # custom epochs
```

The split into train and validation sets never puts segments of one track into both parts.
All classifiers implement `GenreClassifier` (`fit`, `predict_proba`, `save`, `load`) in
`src/music_genre_classification/classifiers/`.

## Models

The app lists the trained models found in `models/` (SVM `svm.joblib`, CNN `cnn.pt`, Transformer
`transformer.pt`) in the sidebar. After uploading a file or sending a Jamendo track, **Analyze**
cuts the first five minutes into 3 s segments, classifies each one and shows the predicted genre,
the share of segments won by every genre, the probabilities over time, a genre-by-time heatmap and
the MFCC features. For Jamendo tracks the prediction is compared with the track's genre tags.

The CNN and Transformer weights were trained in the original (unstructured) version of the project.
Our classes use the same layer names, so those files load unchanged:

```sh
make import-weights                    # copies them from genre_classifier/models to models/
make import-weights WEIGHTS_DIR=path   # or from another directory
```

`models/*.pt` is tracked in git (a few MB) so the app works after a fresh clone; other files in
`models/` are ignored. Models trained with `make train-*` overwrite the files of the same name.

## Makefile

`make` is the single entry point. Without arguments it opens an interactive menu: type the number of
an action and press Enter. Individual targets can be run directly, `make help` lists them:

```sh
make            # interactive menu
make run        # start the app
make check      # format check, lint, mypy, docstrings, tests (what CI runs)
```

## Project layout

```text
src/music_genre_classification/
├── cli.py          # `music-genre-classification`: starts the Streamlit app
├── menu.py         # interactive menu over the make targets
├── features/       # audio → fixed-length segments → MFCC matrices
├── dataset/        # GTZAN preprocessing, the dataset file format, loading and splitting
├── classifiers/    # GenreClassifier protocol, SVM, CNN, Transformer, registry, predictions
├── training/       # training command and evaluation
├── jamendo/        # Jamendo API: client, queries, response parsing, OAuth login
└── ui/             # Streamlit app: Upload tab, analysis, charts
    └── jamendo/    # Jamendo tabs: search, track and album cards, login, library
```

Tests mirror this layout under `tests/`.

## Development

```sh
uv run ruff check        # lint (all rules enabled)
uv run ruff format       # format
uv run mypy src tests    # type-check (strict)
uv run pytest            # tests
uv run pydoclint src     # docstrings match function signatures (Google style)
uv run interrogate src   # every function has a docstring
```

Every function needs a Google-style docstring with `Args:`, `Returns:` and `Raises:` sections where
they apply (classes document their fields under `Attributes:`).

CI runs all of the above on every push to `main` and on pull requests.
