// Runs the P86 engine (engine.js + engine.wasm, compiled from cpp/p86web.cpp) in a Web Worker.
// Messages: {id, type: "init", model, spread} | {id, type: "load", scoring, files: {free, col6}, args}
//           | {id, type: "call", args}. Replies: {id, result: JSON text}.
importScripts("p86web.js", "engine.js");
let M = null;
const ready = createP86().then(m => { M = m; });

function call(args) {
  const all = ["p86", ...args];
  const ptrs = all.map(s => { const n = M.lengthBytesUTF8(s) + 1, p = M._malloc(n); M.stringToUTF8(s, p, n); return p; });
  const argv = M._malloc(4 * (ptrs.length + 1));
  ptrs.forEach((p, i) => M.setValue(argv + 4 * i, p, "i32"));
  M.setValue(argv + 4 * ptrs.length, 0, "i32");
  const r = M._p86_call(ptrs.length, argv);
  const text = M.UTF8ToString(r);
  M._p86_free(r);
  ptrs.forEach(p => M._free(p));
  M._free(argv);
  return text;
}

onmessage = async (e) => {
  const {id, type} = e.data;
  let result;
  try {
    await ready;
    if (type === "init") {
      M.FS.mkdirTree("/data");
      M.FS.writeFile("/data/model.bin", new Uint8Array(e.data.model));
      if (e.data.spread) M.FS.writeFile("/data/spread.bin", new Uint8Array(e.data.spread));
      result = '{"ok": true}';
    } else if (type === "load") {
      const dir = `/data/${e.data.scoring}`;
      M.FS.mkdirTree(dir);
      for (const name of ["free", "col6"]) M.FS.writeFile(`${dir}/${name}.p86t`, new Uint8Array(await P86Data.gunzip(e.data.files[name])));
      result = call(["load", ...e.data.args]);
      for (const name of ["free", "col6"]) M.FS.unlink(`${dir}/${name}.p86t`);   // the engine keeps its own copy
    } else if (type === "call") {
      result = call(e.data.args);
    } else {
      result = JSON.stringify({error: "unknown message " + type});
    }
  } catch (err) {
    result = JSON.stringify({error: String((err && err.message) || err)});
  }
  postMessage({id, result});
};
