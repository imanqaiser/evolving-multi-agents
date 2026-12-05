// Replay mode for the hosted page. The real dashboard asks a Flask server
// (app.py) for each timestep. A static site has no server, so this file answers
// the same three requests from runs that were recorded in advance (data/*.json).
// dashboard.js is unchanged: it cannot tell the difference.
(function () {
    const LEVELS = [1, 4, 7];
    const DEFAULT_LEVEL = 4;
    const realFetch = window.fetch.bind(window);
    const cache = {};
    let data = null;   // The recorded run being played.
    let cursor = 0;    // Which recorded timestep is on screen.
    let runId = 0;

    async function load(level) {
        if (!cache[level]) {
            const response = await realFetch(`data/level${level}.json`);
            if (!response.ok) {
                throw new Error("could not load the recorded run");
            }
            cache[level] = await response.json();
        }
        data = cache[level];
        cursor = 0;
        runId += 1;
    }

    function summary(row, away) {
        const person = data.people[row[0]];
        return { id: row[0], name: person[0], population: person[0][0], position: [row[1], row[2]],
                 age: row[3], resources: row[4], body: person[2], away: Boolean(row[5]) };
    }

    // What the inspector shows for one agent. Only facts that were recorded.
    function details(id) {
        const person = data.people[id];
        if (!person) {
            return null;
        }
        const alive = (agentId) => data.frames[cursor].a.some((row) => row[0] === agentId);
        let row = null;
        for (let index = cursor; index >= 0 && !row; index--) {
            row = data.frames[index].a.find((entry) => entry[0] === id) || null;
        }
        if (!row) {
            return null;
        }
        const genome = {};
        data.meta.genes.forEach((gene, index) => { genome[gene] = person[3][index]; });
        const result = summary(row);
        result.alive = alive(id);
        result.status = result.alive ? "Alive" : "Dead";
        result.generation = person[1];
        result.genome = genome;
        result.parents = person[4].filter((parent) => data.people[parent]).map((parent) =>
            ({ id: parent, name: data.people[parent][0], alive: alive(parent) }));
        result.reproduction_status = "not recorded in the replay";
        result.last_action = "Not recorded in the replay. Run the dashboard locally to see each agent's reasoning.";
        return result;
    }

    // Rebuild the full state the server would have sent for the current timestep.
    function build(since, selectedId) {
        const meta = data.meta;
        const frame = data.frames[cursor];
        const size = meta.grid_size;
        const food = [], farms = [], fertility = [];
        for (let row = 0; row < size; row++) {
            food.push(new Array(size).fill(0));
            farms.push(new Array(size).fill(null));
            fertility.push(new Array(size).fill(null));
        }
        for (const index of meta.fertile) {
            fertility[Math.floor(index / size)][index % size] = 1;
        }
        for (let k = 0; k < frame.f.length; k += 2) {
            food[Math.floor(frame.f[k] / size)][frame.f[k] % size] = frame.f[k + 1];
        }
        for (let k = 0; k < frame.s.length; k += 2) {
            fertility[Math.floor(frame.s[k] / size)][frame.s[k] % size] = frame.s[k + 1];
        }
        for (const index of frame.A) { farms[Math.floor(index / size)][index % size] = "A"; }
        for (const index of frame.B) { farms[Math.floor(index / size)][index % size] = "B"; }

        const history = {};
        for (const column in data.hist) {
            history[column] = data.hist[column].slice(since + 1, cursor + 1);
        }
        const state = Object.assign({}, meta, {
            run_id: runId,
            timestep: frame.t,
            running: frame.run && cursor < data.frames.length - 1,
            food, farms, fertility,
            agents: frame.a.map((row) => summary(row)),
            stats: frame.st,
            history,
            events: data.events.filter((event) => event.timestep > since && event.timestep <= frame.t),
            selected: selectedId === null || selectedId === undefined ? null : details(selectedId),
        });
        delete state.fertile;
        return state;
    }

    window.fetch = async function (url, options) {
        if (typeof url !== "string" || !url.startsWith("/api/")) {
            return realFetch(url, options);
        }
        const body = options && options.body ? JSON.parse(options.body) : {};
        const query = new URL(url, window.location.href).searchParams;
        let since = body.since !== undefined ? body.since : Number(query.get("since") ?? -1);
        let selected = body.selected !== undefined ? body.selected : query.get("selected");
        selected = selected === null ? null : Number(selected);
        if (url.startsWith("/api/reset")) {
            await load(LEVELS.includes(Number(body.level)) ? Number(body.level) : DEFAULT_LEVEL);
            since = -1;
            selected = null;
        } else if (!data) {
            await load(DEFAULT_LEVEL);
            since = -1;
        }
        if (url.startsWith("/api/step")) {
            cursor = Math.min(cursor + Math.max(1, body.steps || 1), data.frames.length - 1);
        }
        const state = build(since, selected);
        return { ok: true, json: async () => state, text: async () => "" };
    };
})();
