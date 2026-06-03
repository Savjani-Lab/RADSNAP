const fs = require('fs');
const html = fs.readFileSync('templates/index.html', 'utf8');
const scriptContent = html.match(/<script>([\s\S]*?)<\/script>/)[1];

try {
    new Function(scriptContent);
    console.log("Syntax OK!");
} catch (e) {
    console.error("Syntax Error: ", e);
}
