// Everything that comes from a document or from the model is set with textContent, never as HTML.

const $ = (id) => document.getElementById(id);
const KEY = "citewell-key";

const OUTCOMES = {
  not_found: "The documents you can read do not contain an answer to this.",
  unsupported: "No stored passage supports this answer, so it is not shown.",
  refused: "Claude declined to answer this.",
  error: "The answer could not be completed.",
};

let polling;

async function call(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { ...options.headers, authorization: `Bearer ${sessionStorage.getItem(KEY)}` },
  });
  if (response.status === 401) {
    const message = "This key is not valid, or it was revoked.";
    signOut(message);
    throw new Error(message);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Error ${response.status}`);
  }
  return response;
}

function signOut(message = "") {
  sessionStorage.removeItem(KEY);
  clearTimeout(polling);
  $("workspace").hidden = $("sign-out").hidden = $("result").hidden = $("passage").hidden = true;
  $("documents").replaceChildren();
  $("who").textContent = "";
  $("sign-in").hidden = false;
  $("sign-in-error").textContent = message;
  $("key").focus();
}

async function open() {
  const me = await (await call("/v1/me")).json();
  $("sign-in").hidden = true;
  $("workspace").hidden = $("sign-out").hidden = false;
  $("who").textContent = `${me.workspace}, ${me.email} (${me.role})`;
  $("upload").hidden = me.role === "viewer";
  $("stub-note").hidden = me.answers !== "stub";
  await loadDocuments();
  $("question").focus();
}

// Documents

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function describe(doc) {
  const attempt = doc.attempts > 1 ? `, attempt ${doc.attempts}` : "";
  if (doc.status === "queued") return doc.error ? `Will be retried: ${doc.error}` : "Waiting";
  if (doc.status === "running") return `Reading${attempt}`;
  if (doc.status === "failed") return doc.error;
  const shared = doc.visibility === "restricted" ? ", restricted" : "";
  return `${plural(doc.passages, "passage")}, version ${doc.indexed_version}${shared}`;
}

async function loadDocuments() {
  clearTimeout(polling);
  const documents = await (await call("/v1/documents")).json();
  $("no-documents").hidden = documents.length > 0;
  $("documents").replaceChildren(
    ...documents.map((doc) => {
      const item = document.createElement("li");
      const status = document.createElement("small");
      status.textContent = describe(doc);
      status.className = doc.status;
      item.append(doc.name, status);
      return item;
    }),
  );
  if (documents.some((doc) => doc.status === "queued" || doc.status === "running")) {
    polling = setTimeout(() => loadDocuments().catch(() => {}), 1000);
  }
}

$("files").addEventListener("change", async () => {
  const errors = [];
  for (const file of $("files").files) {
    try {
      await call(`/v1/documents/${encodeURIComponent(file.name)}`, { method: "PUT", body: file });
    } catch (error) {
      errors.push(`${file.name}: ${error.message}`);
    }
  }
  $("files").value = "";
  $("upload-error").textContent = errors.join("\n");
  await loadDocuments();
});

// Questions

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value.replaceAll("\r\n", "\n");
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const lines = buffer.slice(0, end).split("\n");
      buffer = buffer.slice(end + 2);
      const type = lines.find((line) => line.startsWith("event: "))?.slice(7);
      const data = lines.filter((line) => line.startsWith("data: ")).map((line) => line.slice(6));
      if (type) yield { type, data: JSON.parse(data.join("\n")) };
    }
  }
}

// "aira-2-manual.pdf, page 2 › Care › Battery", or the same without the name
function place(cited, name = cited.document) {
  const pages =
    cited.page_start === null
      ? ""
      : cited.page_start === cited.page_end
        ? `page ${cited.page_start}`
        : `pages ${cited.page_start} to ${cited.page_end}`;
  const start = [name, pages].filter(Boolean).join(", ");
  return [start, ...cited.heading_path].filter(Boolean).join(" › ");
}

function addCitation(cited) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.textContent = cited.number;
  chip.setAttribute("aria-label", `Open source ${cited.number}`);
  chip.addEventListener("click", () => openPassage(cited));
  $("answer").append(chip);

  if ($("citations").children.length >= cited.number) return;
  const item = document.createElement("li");
  const button = document.createElement("button");
  const quote = document.createElement("q");
  const where = document.createElement("span");
  button.type = "button";
  quote.textContent = cited.quote.trim();
  where.textContent = place(cited);
  button.append(quote, where);
  button.addEventListener("click", () => openPassage(cited));
  item.append(button);
  $("citations").append(item);
}

function finish(done) {
  if (done.discard_text) {
    $("answer").replaceChildren();
    $("citations").replaceChildren();
  }
  const outcome = [OUTCOMES[done.status], done.detail].filter(Boolean).join(" ");
  $("outcome").textContent = outcome;
  $("outcome").hidden = !outcome;
  if (done.model) {
    const cost = done.cost_usd === null ? "cost unknown" : `$${Number(done.cost_usd).toFixed(4)}`;
    const tokens = `${done.input_tokens} tokens in, ${done.output_tokens} out`;
    $("cost").textContent = `${done.model}, ${tokens}, ${cost}`;
  }
}

$("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value;
  $("asked").textContent = question;
  $("answer").replaceChildren();
  $("citations").replaceChildren();
  $("cost").textContent = "";
  $("outcome").textContent = "Searching the documents";
  $("outcome").hidden = $("result").hidden = false;
  $("passage").hidden = true;
  $("ask-button").disabled = true;
  let finished = false;
  try {
    const response = await call("/v1/questions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
    });
    for await (const { type, data } of events(response)) {
      if (type === "text") {
        $("outcome").hidden = true;
        $("answer").append(data.text);
      } else if (type === "citation") {
        addCitation(data);
      } else if (type === "done") {
        finished = true;
        finish(data);
      }
    }
    if (!finished) throw new Error("The connection was lost before the answer was complete.");
  } catch (error) {
    // Without the final event nothing says that the text is supported, so it goes away.
    finish({ status: "error", discard_text: true, detail: error.message });
  } finally {
    $("ask-button").disabled = false;
  }
});

// Passages

let opened = 0;

async function openPassage(cited) {
  const turn = ++opened; // a slow answer to an earlier click must not replace a later one
  $("passage-title").textContent = cited.document;
  $("passage-place").textContent = place(cited, "");
  $("passage-before").textContent = $("passage-after").textContent = "";
  try {
    const passage = await (await call(`/v1/passages/${cited.chunk_id}`)).json();
    if (turn !== opened) return;
    // Offsets count Unicode characters, JavaScript strings count UTF-16 units.
    const characters = [...passage.text];
    const cut = (from, to) => characters.slice(from, to).join("");
    const mark = document.createElement("mark");
    mark.textContent = cut(cited.start, cited.end);
    $("passage-text").replaceChildren(cut(0, cited.start), mark, cut(cited.end));
    $("passage-before").textContent = passage.before ?? "";
    $("passage-after").textContent = passage.after ?? "";
  } catch (error) {
    if (turn !== opened) return;
    $("passage-text").textContent = error.message;
  }
  $("passage").hidden = false;
  $("passage").focus();
}

$("close-passage").addEventListener("click", () => {
  $("passage").hidden = true;
});

$("sign-out").addEventListener("click", () => signOut());

$("sign-in").addEventListener("submit", async (event) => {
  event.preventDefault();
  sessionStorage.setItem(KEY, $("key").value.trim());
  $("key").value = "";
  try {
    await open();
  } catch (error) {
    signOut(error.message);
  }
});

if (sessionStorage.getItem(KEY)) open().catch((error) => signOut(error.message));
else signOut();
