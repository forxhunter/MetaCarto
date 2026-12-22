// Headless fCoSE for the MetaCarto layout benchmark.
//
// fCoSE (Balci & Dogrusoz, IEEE TVCG 28(12):4582-4593, 2022) through the
// authors' own implementation, cytoscape.js-fcose. Reads one JSON job on stdin
// and writes one JSON result on stdout:
//
//   in:  { nodes: [id], edges: [[u, v]], seed: int,
//          relative: [{top, bottom, gap} | {left, right, gap}],
//          alignVertical: [[id, ...]], alignHorizontal: [[id, ...]],
//          nodeSize: number, sizes: {id: number}, idealEdgeLength: number }
//   out: { positions: {id: [x, y]}, ms: number, versions: {...} }
//
// fCoSE draws its random numbers from Math.random, which cannot be seeded, so
// a run is not repeatable as shipped. For the benchmark to be reproducible the
// generator is replaced by a seeded one here; the harness measures how much a
// drawing changes with the seed separately.

const cytoscape = require('cytoscape');
const fcose = require('cytoscape-fcose');
cytoscape.use(fcose);

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function run(job) {
  if (job.seed !== null && job.seed !== undefined) {
    Math.random = mulberry32(job.seed);
  }
  const size = job.nodeSize || 60;
  const elements = [];
  const sizes = job.sizes || {};
  for (const id of job.nodes) {
    elements.push({ group: 'nodes', data: { id: String(id), size: sizes[id] || size } });
  }
  job.edges.forEach(([u, v], i) => {
    elements.push({ group: 'edges', data: { id: 'e' + i, source: String(u), target: String(v) } });
  });
  const cy = cytoscape({
    headless: true,
    styleEnabled: true,
    elements,
    style: [{ selector: 'node', style: { width: 'data(size)', height: 'data(size)' } }],
  });

  const options = {
    name: 'fcose',
    quality: 'proof',          // the algorithm's best-quality setting
    randomize: true,           // start from the spectral draft, as in the paper
    animate: false,
    fit: false,
    uniformNodeDimensions: !job.sizes,
    nodeDimensionsIncludeLabels: false,
    packComponents: true,
    idealEdgeLength: job.idealEdgeLength || 180,
    nodeSeparation: 75,
  };
  if (job.nodeRepulsion) options.nodeRepulsion = job.nodeRepulsion;
  if (job.gravity !== undefined && job.gravity !== null) options.gravity = job.gravity;
  if (job.relative && job.relative.length) {
    options.relativePlacementConstraint = job.relative;
  }
  const align = {};
  if (job.alignVertical && job.alignVertical.length) align.vertical = job.alignVertical;
  if (job.alignHorizontal && job.alignHorizontal.length) align.horizontal = job.alignHorizontal;
  if (Object.keys(align).length) options.alignmentConstraint = align;

  const started = process.hrtime.bigint();
  cy.layout(options).run();
  const ms = Number(process.hrtime.bigint() - started) / 1e6;

  const positions = {};
  cy.nodes().forEach((node) => {
    const p = node.position();
    positions[node.id()] = [p.x, p.y];
  });
  cy.destroy();
  return {
    positions,
    ms,
    versions: {
      cytoscape: cytoscape.version,
      fcose: require('cytoscape-fcose/package.json').version,
      node: process.version,
    },
  };
}

let input = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk) => { input += chunk; });
process.stdin.on('end', () => {
  const job = JSON.parse(input);
  // Several jobs in one process, so a model's clusters cost one start-up.
  const jobs = Array.isArray(job) ? job : [job];
  const out = jobs.map(run);
  // Exit explicitly once the result is flushed: with constraints set,
  // Cytoscape leaves a timer running and the process never ends by itself.
  process.stdout.write(JSON.stringify(Array.isArray(job) ? out : out[0]),
                       () => process.exit(0));
});
