Demo Video Link: https://drive.google.com/file/d/1htSpOqR7A460xdAfM2LruJ3HvnGaNBQ5/view?usp=drive_link


Models Link: https://drive.google.com/drive/folders/1HmjXWS6vy_jHBjiu0h7oiCLmy6y4clMb?usp=drive_link

# Frontend: React, Vite and TypeScript

## Screens

| Screen | Route | What it does |
|---|---|---|
| Home | `#/` | Upload the CV (PDF, DOCX or TXT), enter the role and job description, choose the starting difficulty and number of topics. Also lists past interviews. |
| Review | `#/s/{id}` | Edit the extracted name, skills and projects. Order the topics and set the difficulty, then start the interview. |
| Interview | `#/s/{id}` | Shows the current question large on the right and the topic progress and transcript on the left. Ctrl + Enter sends an answer. Unsent text is kept if the page is reloaded. |
| Report | `#/s/{id}/report` | Shows the structured evaluator (teal) and the binary classifier (plum) side by side for every answer. Disagreements are marked in amber. Also shows each question's reference answer and criteria, the routing decision after each answer, and the transcript. The page can be printed or the interview deleted. |

## Display details

- All model and candidate text uses `dir="auto"`, so Arabic displays right-to-left and English left-to-right.
- The font, IBM Plex Sans Arabic, is bundled with the app, so no request goes to a third-party font service.

## Run

The backend must be running on port 8000. The dev server forwards `/api` to it.

```powershell
npm install --cache D:/ais_tmp/npm-cache
npm run dev
```

Then open http://localhost:5173.

To develop without the GPU, start the backend with `MOCK_MODELS=1`. The header then shows "Mock models (test mode)".

`npm run build` type-checks the app and writes `dist/`.
