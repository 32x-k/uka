const stub = `export class Box {
	constructor(...args) { this.args = args; this.children = []; }
	addChild(child) { this.children.push(child); }
}
export class Text {
	constructor(...args) { this.args = args; }
}`;

export async function resolve(specifier, context, nextResolve) {
	if (specifier === "@earendil-works/pi-tui") {
		return { url: `data:text/javascript,${encodeURIComponent(stub)}`, shortCircuit: true };
	}
	return nextResolve(specifier, context);
}
