// Reads JSON [{tex, display}] on stdin, writes JSON [html] on stdout (KaTeX, HTML output only).
const path = require("path");
const katex = require(path.join(__dirname, "pdf_deps", "node_modules", "katex"));
let buf = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (c) => (buf += c));
process.stdin.on("end", () => {
  const items = JSON.parse(buf);
  const out = items.map((it) =>
    katex.renderToString(it.tex, {
      displayMode: !!it.display,
      output: "html",
      throwOnError: true,
      strict: "error",
    })
  );
  process.stdout.write(JSON.stringify(out));
});
