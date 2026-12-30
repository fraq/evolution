'use strict';
// Reuse the exact browser path for machine-generated RGBA, never read untrusted JS.
const { readFileSync } = require('node:fs');
const { extract } = require('./segment');
const [file, width, height, index='0'] = process.argv.slice(2);
const rgba = readFileSync(file);
try {
  const { mask, ...observation } = extract({width:+width,height:+height,data:rgba},{index:+index});
  console.log(JSON.stringify(observation));
} catch (error) {
  console.log(JSON.stringify({error:error.message}));
}
