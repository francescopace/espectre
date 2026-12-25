/*
 * ESPectre - Game tool
 *
 * Part of the website application shell.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';

    /* ================================================================ game */

    const GAME_ORB_POINTS = 100;
    const GAME_START_DELAY_MS = 700;
    const gameGhostImage = new Image();
    gameGhostImage.decoding = 'async';
    gameGhostImage.addEventListener('error', () => {
        gameGhostImage.src = '/assets/images/brand/espectre-logo.svg';
    }, { once: true });
    gameGhostImage.src = '/assets/images/game/arcade-spectre.webp';
    const gameBackdrops = new Map();
    let gameBossImage = null;
    let gameItemImage = null;
    let gamePinkImage = gameLoadSprite(null, 'pink-spectre');

    function gameImageReady(image) {
        return image?.complete && image.naturalWidth > 0;
    }

    function gameLoadSprite(current, name) {
        // Reuse a pending or successful request. Retry failed sprites on the next run.
        if (current && (!current.complete || current.naturalWidth)) return current;
        const image = new Image();
        image.decoding = 'async';
        image.src = '/assets/images/game/arcade-' + name + '.webp';
        return image;
    }

    function gameLoadSprites() {
        gameItemImage = gameLoadSprite(gameItemImage, 'items');
        gameBossImage = gameLoadSprite(gameBossImage, 'bosses');
        if (!game.introSeen || gameLevel().boss === 'glitch') {
            gamePinkImage = gameLoadSprite(gamePinkImage, 'pink-spectre');
        }
    }

    const gameAudio = {
        context: null,
        master: null,
        effects: null,
        musicGain: null,
        track: null,
        motionOscillator: null,
        motionGain: null,
        motionSmoothed: 0,
        enabled: true
    };
    const GAME_BOSS_MUSIC_RATE = 1.08;

    const GAME_LIVES = 3;
    const GAME_SAFE_SECONDS = 2;            // No damage right after a hit.
    const GAME_RECOIL_SECONDS = 0.6;
    const GAME_HEART_SECONDS = 1.3;         // A broken heart rises from the Spectre after a hit.
    const GAME_ENDING_SECONDS = 1.8;        // The last fall plays behind the result.
    const GAME_INTRO_SECONDS = 4.25;
    const GAME_CAGE_OPENS_AT = 1.4;        // Seconds after the last blow.
    const GAME_CAGE_GHOST_SCALE = 0.7;
    const GAME_ROSE_ARRIVES_AT = 3.1;
    const GAME_RESCUE_SECONDS = 4.5;
    const GAME_GRAB_SECONDS = 0.45;         // The force field stops a dodged attack and pulls it in.
    const GAME_THROW_SECONDS = 0.35;        // Flight of the attack back to the boss.
    const GAME_FORCE_COLOR = '158, 200, 255';
    const GAME_MIN_SENSOR_TIMEOUT_MS = 1500;
    const GAME_SENSOR_RECOVERY_MS = 1000;   // Steady readings needed to resume.
    const GAME_CHAIN_STEP = 5;
    const GAME_CHAIN_MAX = 4;
    const GAME_DAMAGE_POINTS = 150;
    const GAME_BOSS_POINTS = 1000;
    const GAME_LIFE_POINTS = 500;
    const GAME_RECORDS_KEY = 'espectre.game.records.v1';

    /*
     * Level times are seconds, never pixels, so every screen gives the same warning.
     * The score covers a one-second window: it rises quickly, but needs about a second,
     * and sometimes more, to notice that the player stopped. Every descent therefore
     * leaves more room than a climb.
     */
    const GAME_LEAD_SECONDS = 3.2;
    const GAME_STEP_SECONDS = 0.0125;
    // At normal speed, allow 900 ms to react and take off, plus one reading up to 300 ms later.
    const GAME_TAKEOFF_MS = 900;
    const GAME_TAKEOFF_BUDGET_MS = GAME_TAKEOFF_MS + 300;
    // Sprites cross the player slowly on narrow screens. The cap keeps the lane change just as long.
    const GAME_HAZARD_HALF_SECONDS = 0.3;
    const GAME_ORB_SPACING = 0.32;
    // Watches, zones, and beams last for a while, so their warning covers a complete stop.
    const GAME_STOP_WARNING_SECONDS = 2.6;
    const GAME_FLY_WARNING_SECONDS = 2.2;
    const GAME_WATCH_GRACE_SECONDS = 0.35;  // One wrong reading must not give the player away.
    const GAME_DRONE_SECONDS = 0.8;         // Time a patrol drone takes to enter or leave.

    const GAME_LEVELS = Object.freeze([
        {
            name: 'The factory',
            theme: 'factory',
            boss: 'router',
            orbShare: 0.8,                  // Share of the orbs for the third star.
            goal: 'Fly through the factory and beat the Router.',
            rule: 'Fly over low obstacles and stay under high ones. Orbs in a row raise the multiplier.',
            // [seconds, obstacle]
            obstacles: [
                [4.6, 'spikes'],
                [8.2, 'aerial_spikes'],
                [11, 'gate'],
                [14.4, 'aerial_spikes'],
                [20.6, 'spikes'], [22, 'gate'], [23.4, 'spikes'],
                [26.8, 'aerial_spikes'], [28.2, 'aerial_spikes'], [29.6, 'aerial_spikes'],
                [35.4, 'aerial_spikes'],
                [37.8, 'gate'],
                [41, 'aerial_spikes'],
                [43.4, 'spikes'],
                [46.6, 'aerial_spikes']
            ],
            watches: [],
            zones: [],
            // [first orb, lane, count]. The groups with no obstacle nearby are optional:
            // resting is safe, and flying for them keeps the chain alive.
            orbs: [
                [4, 'high', 4], [7.9, 'low', 3], [10.6, 'high', 3], [14.1, 'low', 3],
                [16.8, 'high', 5],
                [20.4, 'high', 4], [22.6, 'high', 4], [27, 'low', 4], [29, 'low', 3],
                [31.4, 'high', 4],
                [35.1, 'low', 3], [37.5, 'high', 3], [40.7, 'low', 3], [43.1, 'high', 3], [46.3, 'low', 3]
            ],
            // [seconds, text, action]. Optional cues let the player choose either lane.
            cues: [
                [1.2, 'Move to fly over the spikes', 'fly'],
                [5.3, 'Stop now and land', 'land'],
                [8.9, 'Move again', 'fly'],
                [11.6, 'Stop and stay low', 'land'],
                [15.3, 'Rest, or fly for a longer chain'],
                [18.2, 'Keep moving', 'fly'],
                [24, 'Stop and stay still', 'land'],
                [30.2, 'Rest, or fly and drop in time'],
                [32.7, 'Stop and stay low', 'land'],
                [35.8, 'Move again', 'fly'],
                [38.2, 'Stop and stay low', 'land'],
                [41.4, 'Move again', 'fly'],
                [43.8, 'Stop and stay low', 'land']
            ],
            bossAt: 48.6
        },
        {
            name: 'The patrol',
            theme: 'patrol',
            boss: 'guardian',
            orbShare: 0.9,
            goal: 'Drones patrol the city. Land and stay below their red light, then beat the Guardian.',
            rule: 'The red light searches the air. Stay still to land, and wait below it.',
            obstacles: [
                [4.4, 'spikes'], [12.2, 'gate'], [15.6, 'aerial_spikes'],
                [22.4, 'spikes'], [23.8, 'gate'], [31.4, 'spikes'], [38.4, 'gate']
            ],
            // [seconds, duration]. Nothing on the ground arrives during a watch or right after it.
            watches: [[8, 1.6], [17.6, 2], [27.2, 2], [34.6, 1.6]],
            zones: [],
            orbs: [
                [3.8, 'high', 4], [8.1, 'low', 4], [11.6, 'high', 4], [15.1, 'low', 3], [17.8, 'low', 5],
                [22, 'high', 6], [27.4, 'low', 5], [30.8, 'high', 4], [34.8, 'low', 4], [37.8, 'high', 4],
                // Optional: leave late, or start again at once.
                [5.3, 'high', 3], [10.1, 'high', 4], [20.1, 'high', 4], [24.9, 'high', 3], [29.7, 'high', 3],
                [32, 'high', 3], [36.7, 'high', 3]
            ],
            cues: [
                [1.2, 'Move to fly over the spikes', 'fly'], [9.7, 'All clear: move again', 'fly'],
                [12.8, 'Stop and stay low', 'land'],
                [19.7, 'All clear: move again', 'fly'], [29.3, 'All clear: move again', 'fly'],
                [36.3, 'All clear: move again', 'fly']
            ],
            bossAt: 40.4
        },
        {
            name: 'The storm',
            theme: 'storm',
            boss: 'microwave',
            orbShare: 0.9,
            goal: 'Ride out the storm with long flights and long rests, then overload the Microwave.',
            rule: 'Keep flying over a live floor, and stay down under a storm cloud.',
            obstacles: [],
            watches: [],
            // [seconds, lane to avoid, duration]
            zones: [
                [4.4, 'low', 2.6], [10, 'high', 2.4], [14.6, 'low', 3.2], [20.8, 'high', 3],
                [26, 'low', 3.6], [32.4, 'high', 2.4], [37, 'low', 1.6]
            ],
            orbs: [
                [4.6, 'high', 7], [10.2, 'low', 6], [14.9, 'high', 8], [21, 'low', 8],
                [26.2, 'high', 10], [32.6, 'low', 6], [37, 'high', 4],
                [7.2, 'high', 4], [12.7, 'high', 4], [18, 'high', 4], [24.2, 'high', 4], [29.8, 'high', 4], [35.1, 'high', 4]
            ],
            cues: [],
            bossAt: 39.4
        },
        {
            name: 'The lost signal',
            theme: 'glitch',
            boss: 'glitch',
            orbShare: 0.9,
            goal: 'Beat all three forms of the Glitch to free Rose.',
            rule: 'Watch for red light, live floors, and storm clouds. Only one rule applies at a time.',
            obstacles: [[4.4, 'spikes'], [21.4, 'spikes'], [22.8, 'gate'], [29.2, 'aerial_spikes']],
            watches: [[7.8, 1.6], [26, 2]],
            zones: [[11.6, 'low', 2.6], [17.2, 'high', 2.2], [31.6, 'low', 2.2]],
            orbs: [
                [3.8, 'high', 4], [8, 'low', 4], [11.8, 'high', 7], [17.4, 'low', 6],
                [21, 'high', 6], [26.2, 'low', 5], [28.8, 'low', 3], [31.8, 'high', 6],
                [5.3, 'high', 3], [9.8, 'high', 4], [14.5, 'high', 4], [19.8, 'high', 3], [23.3, 'high', 3], [30.2, 'high', 4]
            ],
            cues: [[1.2, 'Move to fly over the spikes', 'fly'], [19.5, 'Move again', 'fly']],
            bossAt: 35.2
        }
    ]);

    /*
     * A boss has one or more phases, and each phase follows one rule:
     * - waves: dodge every wave. L is low, so fly over it. H is high, so stay down.
     * - watch: dodge the waves while the eye is closed, and land before it opens.
     * - overload: keep moving to fill the boss, then dodge the discharges it releases.
     * A boss loses health only to its own waves and discharges, which the Spectre throws back.
     */
    const GAME_BOSS = Object.freeze({
        introSeconds: 3,
        chargeSeconds: 1.2,
        travelSeconds: 1.6,
        roundPauseSeconds: 1.8,
        floorWaveSeconds: 2.9,      // First floor wave of an overload round.
        floorWaveGapSeconds: 4.4,
        beamSeconds: 1.2,
        beamDescendSeconds: 3,
        beamClimbSeconds: 2.4
    });
    const GAME_BOSSES = Object.freeze({
        router: {
            name: 'Router',
            phases: [{
                rule: 'waves', look: 'router', health: 4,
                cue: 'The Router is awake: dodge a wave to throw it back',
                rounds: [{ waves: 'LHLH', descend: 3, climb: 2.4 }]
            }]
        },
        guardian: {
            name: 'Guardian',
            phases: [{
                rule: 'watch', look: 'guardian', health: 6,
                cue: 'The Guardian: throw its waves back, and freeze before its eye opens',
                rounds: [
                    { waves: 'LL', repeat: 1.5, hold: 1.6 },
                    { waves: 'LH', descend: 3, hold: 2 },
                    { waves: 'LHL', descend: 3, climb: 2.4, hold: 2.4 }
                ]
            }]
        },
        microwave: {
            name: 'Microwave',
            phases: [{
                rule: 'overload', look: 'microwave', health: 8,
                cue: 'The Microwave: keep moving to overload it, then stop',
                rounds: [{ seconds: 3.5, beams: 'H' }, { seconds: 4, beams: 'HL' }, { seconds: 5, beams: 'HLH' }]
            }]
        },
        glitch: {
            name: 'Glitch',
            phases: [
                {
                    rule: 'waves', look: 'router', health: 5,
                    cue: 'The Glitch copies the Router: dodge a wave to throw it back',
                    rounds: [{ waves: 'LHLHL', descend: 2.9, climb: 2.2, repeat: 1.4 }]
                },
                {
                    rule: 'watch', look: 'guardian', health: 4,
                    cue: 'Now it copies the Guardian: freeze before the eye opens',
                    rounds: [{ waves: 'LL', repeat: 1.5, hold: 1.6 }, { waves: 'LL', repeat: 1.4, hold: 2 }]
                },
                {
                    rule: 'overload', look: 'microwave', health: 3,
                    cue: 'Now it copies the Microwave: overload it, then stop',
                    rounds: [{ seconds: 3.5, beams: 'H' }, { seconds: 4, beams: 'HL' }]
                }
            ]
        }
    });
    const GAME_WAVE_SETTLE = 0.5;           // Share of its flight a wave takes to reach its lane.
    const GAME_TUTORIAL = Object.freeze([
        {
            flying: true,
            text: 'Move to fly: wave your arms, or sway if you are seated',
            demo: 'Hold Space or press the game to fly',
            hint: 'Not flying? Move more, or lower the movement needed to fly'
        },
        {
            flying: false,
            text: 'Now stop and stay still to land',
            demo: 'Now let go to land',
            hint: 'Still flying? Keep everyone still, or raise the movement needed to fly'
        }
    ]);
    const GAME_TUTORIAL_HOLD_SECONDS = 0.5;
    const GAME_TUTORIAL_HINT_SECONDS = 8;

    const game = {
        level: 1,
        phase: 'idle',   // idle | intro | tutorial | ready | running | paused | done
        introSeen: false,
        reducedMotion: false,
        stage: 'course', // course | boss
        score: 0,
        orbs: 0,
        shownStats: {},
        distance: 0,
        elapsed: 0,
        raf: null,
        previewRaf: null,
        readyTimer: null,
        lastFrameAt: 0,
        previewLastFrameAt: 0,
        flightActive: false,
        manualFlight: false,
        headroom: 0,     // Height that the status panel covers.
        width: 840,
        height: 340,
        dpr: 1,
        ctx: null,
        player: { x: 0, y: 0, size: 54, vy: 0, grounded: true },
        entities: [],
        particles: [],
        strikes: [],     // Dodged attacks on their way back.
        hitFlash: 0,
        ending: 0,
        lives: GAME_LIVES,
        hits: 0,
        chain: 0,
        orbsSeen: 0,
        safeTime: 0,
        levelTime: 0,
        timeline: [],
        cues: [],
        cueUntil: 0,
        cue: '',
        cueAction: '',
        boss: null,
        checkpoint: null,
        won: false,
        stars: 0,
        lastTelemetryAt: 0,
        steadySince: null,
        waitingForReading: false,
        pausedCue: null,
        tutorial: { step: 0, held: 0, waited: 0 },
        tutorialDone: new Set(),
        records: null,
        hadStoredRecords: false,
        shownRecord: ''
    };

    function gameLoadBackdrop() {
        const { theme } = gameLevel();
        if (gameBackdrops.has(theme)) return gameBackdrops.get(theme).ready;
        const image = new Image();
        image.decoding = 'async';
        const base = '/assets/images/game/' + theme;
        const ready = new Promise((resolve) => {
            const finish = (loaded) => {
                image.removeEventListener('load', handleLoad);
                image.removeEventListener('error', handleError);
                if (loaded && theme === gameLevel().theme) gameDraw();
                resolve(loaded ? image : null);
            };
            const handleLoad = () => finish(true);
            const handleError = () => {
                if (theme === gameLevel().theme && image.src.endsWith('.avif')) {
                    image.src = base + '.webp';
                } else {
                    // Retry on a new run or selection, never in the render loop.
                    gameBackdrops.delete(theme);
                    finish(false);
                }
            };
            image.addEventListener('load', handleLoad);
            image.addEventListener('error', handleError);
            image.src = base + '.avif';
        });
        gameBackdrops.set(theme, { image, ready });
        return ready;
    }

    function gameSet(selector, value) {
        const el = $(selector);
        if (el && el.textContent !== value) el.textContent = value;
    }

    function gameMsg(message) {
        gameSet('.js-game-msg', message);
    }

    function gameAudioEnsure() {
        if (!gameAudio.enabled) return null;
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        if (!AudioContext) return null;
        if (!gameAudio.context) {
            try {
                gameAudio.context = new AudioContext();
            } catch (error) {
                // A browser can deny audio even after a user gesture.
                return null;
            }
            gameAudio.master = gameAudio.context.createGain();
            gameAudio.master.gain.value = 0.32;
            gameAudio.master.connect(gameAudio.context.destination);
            gameAudio.effects = gameAudio.context.createGain();
            gameAudio.effects.connect(gameAudio.master);
            gameAudio.musicGain = gameAudio.context.createGain();
            gameAudio.musicGain.gain.value = 0.22;
            gameAudio.musicGain.connect(gameAudio.master);
            gameAudio.motionGain = gameAudio.context.createGain();
            gameAudio.motionGain.gain.value = 0.0001;
            gameAudio.motionGain.connect(gameAudio.master);
        }
        gameAudio.effects.gain.setValueAtTime(1, gameAudio.context.currentTime);
        gameAudio.context.resume().catch(() => {});
        return gameAudio.context;
    }

    function gameTone(frequency, start, duration, {
        type = 'sine',
        gain = 0.1,
        endFrequency = frequency
    } = {}) {
        const context = gameAudio.context;
        if (!context || !frequency) return;
        const oscillator = context.createOscillator();
        const envelope = context.createGain();
        oscillator.type = type;
        oscillator.frequency.setValueAtTime(frequency, start);
        oscillator.frequency.exponentialRampToValueAtTime(Math.max(1, endFrequency), start + duration);
        envelope.gain.setValueAtTime(0.0001, start);
        envelope.gain.exponentialRampToValueAtTime(gain, start + Math.min(0.025, duration * 0.2));
        envelope.gain.exponentialRampToValueAtTime(0.0001, start + duration);
        oscillator.connect(envelope);
        envelope.connect(gameAudio.effects);
        oscillator.start(start);
        oscillator.stop(start + duration + 0.03);
    }

    function gamePlaySound(kind) {
        const context = gameAudioEnsure();
        if (!context) return;
        const now = context.currentTime + 0.01;
        if (kind === 'start') {
            gameTone(392, now, 0.09, { type: 'triangle', gain: 0.09, endFrequency: 523 });
            gameTone(523, now + 0.1, 0.14, { type: 'triangle', gain: 0.1, endFrequency: 659 });
        } else if (kind === 'orb') {
            gameTone(740, now, 0.06, { type: 'sine', gain: 0.08, endFrequency: 880 });
            gameTone(1047, now + 0.065, 0.12, { type: 'sine', gain: 0.07, endFrequency: 1319 });
        } else if (kind === 'hit') {
            gameTone(176, now, 0.28, { type: 'sawtooth', gain: 0.12, endFrequency: 48 });
            gameTone(88, now + 0.04, 0.35, { type: 'triangle', gain: 0.12, endFrequency: 34 });
        } else if (kind === 'warn_low') {
            gameTone(196, now, 0.16, { type: 'square', gain: 0.05 });
            gameTone(147, now + 0.18, 0.24, { type: 'square', gain: 0.05 });
        } else if (kind === 'warn_high') {
            gameTone(587, now, 0.16, { type: 'square', gain: 0.04 });
            gameTone(784, now + 0.18, 0.24, { type: 'square', gain: 0.04 });
        } else if (kind === 'dodge') {
            gameTone(330, now, 0.18, { type: 'triangle', gain: 0.1, endFrequency: 988 });
        } else if (kind === 'force') {
            gameTone(74, now, GAME_GRAB_SECONDS, { type: 'triangle', gain: 0.14, endFrequency: 196 });
            gameTone(196, now + GAME_GRAB_SECONDS, GAME_THROW_SECONDS, { type: 'triangle', gain: 0.12, endFrequency: 62 });
        } else if (kind === 'strike') {
            gameTone(247, now, 0.14, { type: 'square', gain: 0.05, endFrequency: 92 });
        } else if (kind === 'win') {
            [523, 659, 784, 1047].forEach((note, index) => {
                gameTone(note, now + index * 0.13, 0.26, { type: 'triangle', gain: 0.1 });
            });
        }
    }

    async function gameLoadMusic(context, theme) {
        const response = await fetch('/assets/audio/game/' + theme + '.mp3');
        if (!response.ok) throw new Error('Game music unavailable');
        return context.decodeAudioData(await response.arrayBuffer());
    }

    function gameBeforeCountdown() {
        return game.phase === 'intro' || game.phase === 'tutorial';
    }

    function gameHasLiveInput() {
        return hasLiveDetection() && !game.waitingForReading;
    }

    function gameCanPlayMusic() {
        return game.phase === 'ready' || game.phase === 'running'
            || (gameBeforeCountdown() && gameHasLiveInput());
    }

    async function gameStartMusic() {
        const context = gameAudioEnsure();
        if (!context) return;
        const { theme } = gameLevel();
        // Keep only this level's decoded loop, including while a retry is loading.
        if (gameAudio.track?.theme !== theme) {
            gameAudio.track = { theme, buffer: gameLoadMusic(context, theme), offset: 0, source: null };
        }
        const track = gameAudio.track;
        try {
            const buffer = await track.buffer;
            // A mute, pause, or level change can happen while the file is loading.
            if (track !== gameAudio.track || track.source || !gameAudio.enabled || !gameCanPlayMusic()) return;
            const source = context.createBufferSource();
            source.buffer = buffer;
            source.loop = true;
            source.playbackRate.value = game.stage === 'boss' ? GAME_BOSS_MUSIC_RATE : 1;
            source.connect(gameAudio.musicGain);
            track.startedAt = context.currentTime;
            source.start(track.startedAt, track.offset);
            track.source = source;
        } catch (error) {
            // Gameplay and effects continue. The next unmute or retry can request the file again.
            if (gameAudio.track === track) gameAudio.track = null;
        }
    }

    // Remember the playhead before a pause or the change of pace at the boss.
    function gameRememberMusicPosition(track) {
        const now = gameAudio.context.currentTime;
        const elapsed = (now - track.startedAt) * track.source.playbackRate.value;
        track.offset = (track.offset + elapsed) % track.source.buffer.duration;
        track.startedAt = now;
    }

    function gameStartMotionSound() {
        const context = gameAudioEnsure();
        if (!context || gameAudio.motionOscillator) return;
        gameAudio.motionOscillator = context.createOscillator();
        gameAudio.motionOscillator.type = 'sine';
        gameAudio.motionOscillator.frequency.value = 100;
        gameAudio.motionOscillator.connect(gameAudio.motionGain);
        gameAudio.motionOscillator.start();
    }

    function gameUpdateMotionSound(dt) {
        if (!gameAudio.context || !gameAudio.motionOscillator || !gameAudio.motionGain) return;
        const tau = evaluationIntervalMs() / 2000;
        const alpha = 1 - Math.exp(-dt / tau);
        gameAudio.motionSmoothed += (energyFraction() - gameAudio.motionSmoothed) * alpha;
        const context = gameAudio.context;
        const now = context.currentTime;
        const frequency = 96 * Math.pow(2, gameAudio.motionSmoothed * 1.8);
        const audible = gameAudio.enabled && game.flightActive && (game.phase === 'ready' || game.phase === 'running');
        gameAudio.motionOscillator.frequency.setTargetAtTime(frequency, now, 0.06);
        gameAudio.motionGain.gain.setTargetAtTime(
            audible ? 0.014 + gameAudio.motionSmoothed * 0.05 : 0.0001,
            now,
            0.08
        );
    }

    function gameStopMusic() {
        const { track } = gameAudio;
        if (track?.source) {
            gameRememberMusicPosition(track);
            track.source.stop();
            track.source.disconnect();
            track.source = null;
        }
        if (gameAudio.context && gameAudio.motionGain) {
            gameAudio.motionGain.gain.setTargetAtTime(0.0001, gameAudio.context.currentTime, 0.06);
        }
    }

    function gameRenderSoundControl() {
        const button = $('.js-game-sound');
        if (!button) return;
        button.textContent = gameAudio.enabled ? 'Sound on' : 'Sound off';
        button.setAttribute('aria-label', gameAudio.enabled ? 'Mute game audio' : 'Enable game audio');
        button.setAttribute('aria-pressed', String(gameAudio.enabled));
    }

    // Effects can be scheduled ahead, so this also silences the ones still to come.
    function gameSilenceEffects() {
        if (gameAudio.context) gameAudio.effects.gain.setValueAtTime(0, gameAudio.context.currentTime);
    }

    function gameToggleSound() {
        gameAudio.enabled = !gameAudio.enabled;
        if (!gameAudio.enabled) {
            gameStopMusic();
            gameSilenceEffects();
        } else if (gameCanPlayMusic()) {
            void gameStartMusic();
            if (!gameBeforeCountdown()) gameStartMotionSound();
        } else if (game.phase === 'paused') {
            gameAudioEnsure();
        }
        gameRenderSoundControl();
    }

    function gameSetPhase(phase, badge = '') {
        game.phase = phase;
        const screen = $('.game-screen');
        const scene = phase === 'intro' ? 'intro' : gameRescuing() ? 'rescue' : '';
        if (screen) {
            // The final win keeps the field layout, including when its results appear.
            screen.dataset.phase = gameGlitchDefeated() ? 'reunion' : phase;
            screen.dataset.scene = scene;
            screen.dataset.input = conn.mode;
        }
        if (scene === 'rescue') badge = '';
        $('.js-game-badge').hidden = !badge;
        gameSet('.js-game-badge', badge);
        const playing = phase === 'ready' || phase === 'running' || phase === 'paused';
        const play = $('.js-game-start');
        if (play) play.hidden = playing || phase === 'tutorial' || Boolean(scene);
        const secondary = $('.js-game-secondary');
        if (secondary) {
            secondary.hidden = playing || phase === 'idle';
            secondary.textContent = scene === 'intro' ? 'Skip intro' : scene === 'rescue' ? 'Results'
                : phase === 'tutorial' ? 'Skip tutorial' : 'Change level';
        }
        const levels = $('.js-game-levels');
        if (levels) levels.hidden = phase !== 'idle';
        // The level is a fixed challenge, so its controls stay fixed too.
        ['.js-game-threshold', '.js-game-fullscreen-threshold'].forEach((selector) => {
            const slider = $(selector);
            if (slider) slider.disabled = gameThresholdLocked();
        });
        gameSyncFullscreenButton();
        // Keep the reunion heart fixed when the stars replace the in-game counters.
        if (phase !== 'done') gameMeasureHeadroom();
    }

    function gameSetCue(text, action = '') {
        if (game.cue === text && game.cueAction === action) return;
        game.cue = text;
        game.cueAction = action;
        const cue = $('.js-game-cue');
        if (!cue) return;
        cue.textContent = text;
        cue.dataset.action = action;
        cue.hidden = !text;
        gameSet('.js-game-announcer', text);
    }

    function gameThresholdLocked() {
        return ['ready', 'running', 'paused'].includes(game.phase);
    }

    /* ------------------------------------------------------------- records */

    function gameReadRecords() {
        if (!game.records) gameLoadRecords();
        return game.records;
    }

    // Another tab may have saved since, so merge the best of both instead of replacing either.
    function gameLoadRecords() {
        game.records ||= {};
        try {
            const raw = window.localStorage.getItem(GAME_RECORDS_KEY);
            // A deletion can precede its storage event. Keep memory-only records
            // when the browser has never allowed a write.
            if (raw === null && game.hadStoredRecords) game.records = {};
            game.hadStoredRecords = raw !== null;
            const saved = JSON.parse(raw);
            Object.entries(saved || {}).forEach(([key, record]) => {
                const score = Number(record?.score);
                const stars = Number(record?.stars);
                if (!Number.isSafeInteger(score) || score < 0) return;
                const known = game.records[key] || { score: 0, stars: 0 };
                game.records[key] = {
                    score: Math.max(known.score, score),
                    stars: Math.max(known.stars, Number.isInteger(stars) ? Math.min(3, stars) : 0)
                };
            });
        } catch (error) {
            // Private browsing can block storage. Records then last until the page closes.
        }
    }

    // The demo reacts faster than a sensor, so the two never share a record.
    function gameRecordKey(level = game.level) {
        return 'level' + level + '.' + (connectionInputMode() === 'demo' ? 'demo' : 'sensor');
    }

    function gameRecord(level) {
        return gameReadRecords()[gameRecordKey(level)] || { score: 0, stars: 0 };
    }

    function gameSaveRecord() {
        gameLoadRecords();
        const record = gameRecord();
        game.records[gameRecordKey()] = {
            score: Math.max(record.score, game.score),
            stars: Math.max(record.stars, game.stars)
        };
        try {
            window.localStorage.setItem(GAME_RECORDS_KEY, JSON.stringify(game.records));
            game.hadStoredRecords = true;
        } catch (error) {
            // The record stays in memory.
        }
    }

    function gameFullscreenElement() {
        return document.fullscreenElement || document.webkitFullscreenElement || null;
    }

    function gameSyncFullscreenButton() {
        const screen = $('.game-screen');
        const button = $('.js-game-fullscreen');
        if (!screen || !button) return;
        const supported = Boolean(
            (screen.requestFullscreen || screen.webkitRequestFullscreen)
            && (document.exitFullscreen || document.webkitExitFullscreen)
        );
        const active = gameFullscreenElement() === screen;
        button.hidden = !supported;
        button.textContent = active ? 'Exit full screen' : 'Full screen';
        button.setAttribute('aria-label', active ? 'Exit fullscreen' : 'Enter fullscreen');
        button.setAttribute('aria-pressed', String(active));
    }

    function gameExitFullscreen() {
        const screen = $('.game-screen');
        if (!screen || gameFullscreenElement() !== screen) return;
        const exit = document.exitFullscreen || document.webkitExitFullscreen;
        if (!exit) return;
        Promise.resolve(exit.call(document)).catch(() => {});
    }

    async function gameToggleFullscreen() {
        const screen = $('.game-screen');
        if (!screen) return;
        if (gameFullscreenElement() === screen) {
            gameExitFullscreen();
            return;
        }
        const request = screen.requestFullscreen || screen.webkitRequestFullscreen;
        if (!request) return;
        try {
            await request.call(screen);
        } catch (error) {
            toast('Full screen is unavailable.');
        }
    }

    function gameOnFullscreenChange() {
        gameSyncFullscreenButton();
        requestAnimationFrame(gameResizeCanvas);
        if (gameFullscreenElement() === $('.game-screen')) {
            $('.js-game-canvas').focus({ preventScroll: true });
        }
    }

    function gameGroundY() {
        return game.height * 0.79;
    }

    function gamePlayerSize() {
        return Math.max(38, Math.min(58, game.height * 0.17));
    }

    function gameFlightY() {
        const size = game.player.size || gamePlayerSize();
        return Math.max(game.height * 0.14, gameGroundY() - size - game.height * 0.34);
    }

    function gameResetPlayer() {
        const size = gamePlayerSize();
        game.player = {
            x: game.width * 0.14,
            y: gameGroundY() - size,
            size,
            vy: 0,
            grounded: true
        };
    }

    // The counters stay over the playing field until a centered results panel replaces them.
    function gameMeasureHeadroom() {
        const status = $('.game-status');
        const canvas = $('.js-game-canvas');
        if ((game.phase === 'done' && !gameGlitchDefeated()) || !status?.getBoundingClientRect) return;
        const controls = $('.game-screen-controls').getBoundingClientRect();
        const bottom = Math.max(controls.bottom, status.getBoundingClientRect().bottom);
        game.headroom = Math.max(0, bottom - canvas.getBoundingClientRect().top);
    }

    function gameResizeCanvas() {
        const canvas = $('.js-game-canvas');
        if (!canvas) return;
        const rect = canvas.getBoundingClientRect();
        if (rect.width < 1 || rect.height < 1) return;

        const oldHeight = game.height;
        const oldGround = gameGroundY();
        const oldSize = game.player.size;
        const air = oldGround - (game.player.y + oldSize);
        game.width = rect.width;
        game.height = rect.height;
        game.dpr = Math.min(2, window.devicePixelRatio || 1);
        gameMeasureHeadroom();
        canvas.width = Math.round(game.width * game.dpr);
        canvas.height = Math.round(game.height * game.dpr);
        game.ctx = canvas.getContext('2d');
        if (!game.ctx) return;
        game.ctx.setTransform(game.dpr, 0, 0, game.dpr, 0, 0);

        const scaleY = oldHeight > 0 ? game.height / oldHeight : 1;
        const size = gamePlayerSize();
        game.player.x = game.width * 0.14;
        game.player.size = size;
        const maxAir = Math.max(0, gameGroundY() - size - gameFlightY());
        game.player.y = gameGroundY() - size - Math.min(maxAir, Math.max(0, air * scaleY));
        game.entities.forEach((entity) => {
            if (entity.kind === 'watch') return;
            if (entity.kind === 'wave') {
                Object.assign(entity, gameWaveBox(entity.lane));
            } else if (entity.kind === 'zone' || entity.kind === 'beam') {
                Object.assign(entity, gameLaneBox(entity));
            } else if (entity.kind === 'orb') {
                entity.y = gameOrbY(entity.lane);
                entity.radius = Math.max(5, Math.min(8, size * 0.12));
            } else {
                const dimensions = gameObstacleDimensions(entity.obstacleKind);
                entity.w = dimensions.w;
                entity.h = dimensions.h;
                entity.y = gameObstacleY(entity.obstacleKind, entity.h);
            }
            gameMoveLevelEntity(entity);
        });
        gameDraw();
    }

    // Physics can take several steps per frame. Paint only the counters that changed.
    function gameUpdateCounters() {
        const shown = game.shownStats;
        const multiplier = gameMultiplier();
        const hurt = game.safeTime > GAME_SAFE_SECONDS - GAME_HEART_SECONDS;
        if (shown.score !== game.score) {
            shown.score = game.score;
            gameSet('.js-game-score', String(game.score));
        }
        if (shown.lives !== game.lives) {
            shown.lives = game.lives;
            gameSet('.js-game-lives', '♥'.repeat(game.lives) + '♡'.repeat(GAME_LIVES - game.lives));
            gameSet('.js-game-lives-label', game.lives + ' of ' + GAME_LIVES + ' lives');
        }
        if (shown.hurt !== hurt) {
            shown.hurt = hurt;
            const screen = $('.game-screen');
            if (screen) screen.dataset.hurt = String(hurt);
        }
        if (shown.multiplier !== multiplier) {
            shown.multiplier = multiplier;
            gameSet('.js-game-chain', '×' + multiplier);
        }
    }

    function gameUpdateStats() {
        gameUpdateCounters();
        game.shownRecord = gameRecordKey();
        gameSet('.js-game-best', String(gameRecord().score));
        GAME_LEVELS.forEach(({ name }, index) => {
            const number = index + 1;
            const { stars } = gameRecord(number);
            gameSet('.js-game-level' + number + '-stars', gameStarText(stars));
            const button = $('.js-game-level' + number);
            if (button) button.setAttribute('aria-label', `Level ${number}, ${name}, ${stars} of 3 stars`);
        });
    }

    function gameStarText(stars) {
        return '★'.repeat(stars) + '☆'.repeat(3 - stars);
    }

    function gameMultiplier() {
        return Math.min(GAME_CHAIN_MAX, 1 + Math.floor(game.chain / GAME_CHAIN_STEP));
    }

    function reportGameAbandon(reason) {
        if (game.phase === 'done' && reason !== 'restart') gameSilenceEffects();
        if (game.phase === 'idle' || game.phase === 'done') return;
        if (!gameBeforeCountdown()) {
            track('game_abandon', {
                input_mode: connectionInputMode(),
                score: game.score,
                distance: Math.floor(game.distance),
                reason
            });
        }
        gameReset();
    }

    function gameClearRun() {
        Object.assign(game, {
            stage: 'course', score: 0, orbs: 0, distance: 0, elapsed: 0,
            entities: [], particles: [], strikes: [], hitFlash: 0, ending: 0,
            lives: GAME_LIVES, hits: 0, chain: 0, orbsSeen: 0,
            safeTime: 0, levelTime: 0, timeline: [], cues: [], boss: null, won: false, stars: 0
        });
        gameSetCue('');
    }

    function gameLevel() {
        return GAME_LEVELS[game.level - 1];
    }

    function gameBoss() {
        return GAME_BOSSES[gameLevel().boss];
    }

    function gameSelectLevel(level) {
        if (game.phase !== 'idle') return;
        game.level = level;
        gameRenderLevel();
        gameMsg(gameLevel().goal);
        gameUpdateStats();
        gameDraw();
    }

    function gameRenderLevel() {
        const screen = $('.game-screen');
        if (screen) screen.dataset.theme = gameLevel().theme;
        void gameLoadBackdrop();
        GAME_LEVELS.forEach((level, index) => {
            const button = $('.js-game-level' + (index + 1));
            if (button) button.setAttribute('aria-pressed', String(game.level === index + 1));
        });
        gameSet('.js-game-level-name', gameLevel().name);
    }

    function gameReset() {
        // The device session can reset while the game fragment is still loading.
        if (!$('.game-screen')) return;
        clearTimeout(game.readyTimer);
        cancelAnimationFrame(game.raf);
        cancelAnimationFrame(game.previewRaf);
        game.raf = null;
        game.previewRaf = null;
        gameClearRun();
        game.checkpoint = null;
        game.waitingForReading = false;
        game.flightActive = false;
        game.manualFlight = false;
        gameAudio.motionSmoothed = 0;
        gameStopMusic();
        gameSetPhase('idle', 'READY');
        gameMsg(gameLevel().goal);
        gameUpdateStats();
        const start = $('.js-game-start');
        if (start) start.textContent = 'Start game';
        gameResetPlayer();
        gameDraw();
        gameStartPreview();
    }

    function gameObstacleDimensions(kind) {
        const size = game.player.size || gamePlayerSize();
        if (kind === 'aerial_spikes') return { w: size * 1.12, h: size * 0.7 };
        if (kind === 'gate') return { w: size * 0.76, h: size * 0.86 };
        return { w: size * 1.08, h: size * 0.56 };
    }

    function gameObstacleY(kind, height) {
        if (kind === 'aerial_spikes') return gameFlightY() + game.player.size * 0.1;
        return gameGroundY() - height;
    }

    function gameAddObstacle(kind) {
        const dimensions = gameObstacleDimensions(kind);
        game.entities.push({
            kind: 'obstacle',
            obstacleKind: kind,
            x: 0,
            y: gameObstacleY(kind, dimensions.h),
            ...dimensions
        });
    }

    function gameOrbY(lane) {
        const size = game.player.size || gamePlayerSize();
        return lane === 'high'
            ? gameFlightY() + size * 0.5
            : gameGroundY() - size * 0.46;
    }

    function gameAddOrb(lane) {
        game.entities.push({
            kind: 'orb',
            x: 0,
            y: gameOrbY(lane),
            lane,
            radius: Math.max(5, Math.min(8, game.player.size * 0.12)),
            phase: Math.random() * Math.PI * 2
        });
    }

    function gameBurst(orb, color = '#ffd078') {
        for (let i = 0; i < 9; i += 1) {
            const angle = (Math.PI * 2 * i) / 9;
            const speed = 28 + Math.random() * 48;
            game.particles.push({
                x: orb.x,
                y: orb.y,
                vx: Math.cos(angle) * speed,
                vy: Math.sin(angle) * speed,
                life: 0.42,
                color
            });
        }
    }

    function gameFinish() {
        gameStopMusic();
        gameSetCue('');
        if (game.won) {
            game.stars = gameStars().filter((star) => star.earned).length;
            gamePlaySound('win');
        } else {
            game.hitFlash = 1;
            gamePlaySound('hit');
        }
        gameSaveRecord();
        const retryBoss = !game.won && Boolean(game.checkpoint);
        if (retryBoss) game.checkpoint.hits = game.hits;
        else game.checkpoint = null;
        gameSetPhase('done', game.won ? gameBoss().name.toUpperCase() + ' DEFEATED' : 'GAME OVER');
        const screen = $('.game-screen');
        if (screen) screen.dataset.result = game.won ? 'won' : 'lost';
        gameSet('.js-game-stars', gameStarText(game.stars));
        gameMsg(gameLevelSummary());
        gameUpdateStats();
        $('.js-game-start').textContent = retryBoss ? 'Retry boss' : gameHasNextLevel() ? 'Next level' : 'Play again';
        track('game_over', {
            input_mode: connectionInputMode(),
            score: game.score,
            orbs: game.orbs,
            distance: Math.floor(game.distance)
        });
    }

    function gameHasNextLevel() {
        return game.won && game.level < GAME_LEVELS.length;
    }

    function gameGlitchDefeated() {
        return game.phase === 'done' && game.won && gameLevel().boss === 'glitch';
    }

    function gameRescuing() {
        return gameGlitchDefeated() && game.ending < GAME_RESCUE_SECONDS;
    }

    // Retrying the boss keeps the hits already taken, so a retry cannot earn the second star.
    function gameStars() {
        return [
            { earned: game.won, goal: 'beat the ' + gameBoss().name },
            { earned: game.won && game.hits <= 1, goal: 'take no more than one hit' },
            {
                earned: game.won && game.orbs >= Math.ceil(game.orbsSeen * gameLevel().orbShare),
                goal: 'collect ' + Math.round(gameLevel().orbShare * 100) + '% of the orbs'
            }
        ];
    }

    function gameLevelSummary() {
        if (!game.won) {
            return game.checkpoint
                ? 'The ' + gameBoss().name + ' won this time. Retry from the fight with three lives.'
                : 'Out of lives with ' + game.score + ' points. Stop early: landing takes about a second.';
        }
        const rescue = gameLevel().boss === 'glitch' ? 'You freed Rose! ' : '';
        const summary = rescue + game.stars + (game.stars === 1 ? ' star' : ' stars') + ' and ' + game.score + ' points.';
        const missed = gameStars().filter((star) => !star.earned).map((star) => star.goal);
        return missed.length ? summary + ' For more stars, ' + missed.join(', and ') + '.' : summary + ' Perfect run.';
    }

    function gameSetFlight(active) {
        game.flightActive = Boolean(active);
    }

    function gameUpdatePlayer(dt) {
        const ground = gameGroundY();
        const player = game.player;
        const targetY = game.flightActive ? gameFlightY() : ground - player.size;
        const responseSeconds = game.flightActive ? 0.15 : 0.18;
        const blend = 1 - Math.exp(-dt / responseSeconds);
        const previousY = player.y;
        player.y += (targetY - player.y) * blend;
        player.vy = dt > 0 ? (player.y - previousY) / dt : 0;
        player.grounded = Math.abs(player.y - (ground - player.size)) < 1;
    }

    function gamePreviewing() {
        return route === 'tool-game' && Boolean(conn.mode)
            && ['idle', 'intro', 'tutorial', 'ready'].includes(game.phase);
    }

    function gamePreviewFrame(now) {
        if (!gamePreviewing()) {
            game.previewRaf = null;
            return;
        }
        const dt = Math.min(0.05, Math.max(0, (now - game.previewLastFrameAt) / 1000));
        game.previewLastFrameAt = now;
        if (gameHasLiveInput()) {
            game.elapsed += dt;
            gameUpdatePlayer(dt);
            gameUpdateMotionSound(dt);
            if (game.phase === 'intro') gameUpdateIntro();
            else if (game.phase === 'tutorial') gameUpdateTutorial(dt);
        }
        gameDraw();
        game.previewRaf = requestAnimationFrame(gamePreviewFrame);
    }

    function gameStartPreview() {
        if (game.previewRaf || !gamePreviewing()) return;
        game.previewLastFrameAt = performance.now();
        game.previewRaf = requestAnimationFrame(gamePreviewFrame);
    }

    function gameStopPreview() {
        cancelAnimationFrame(game.previewRaf);
        game.previewRaf = null;
    }

    function gamePlayerHitbox() {
        const player = game.player;
        return {
            x: player.x + player.size * 0.18,
            y: player.y + player.size * 0.12,
            w: player.size * 0.64,
            h: player.size * 0.76
        };
    }

    function gameObstacleHitbox(entity) {
        return {
            x: entity.x + 3,
            y: entity.y + 4,
            w: Math.max(1, entity.w - 6),
            h: Math.max(1, entity.h - 4)
        };
    }

    function gameUpdateParticles(dt) {
        game.particles.forEach((particle) => {
            particle.x += particle.vx * dt;
            particle.y += particle.vy * dt;
            particle.vy += game.height * 1.05 * dt;
            particle.life -= dt;
        });
        game.particles = game.particles.filter((particle) => particle.life > 0);
    }

    function gameUpdate(dt) {
        game.elapsed += dt;
        gameUpdateMotionSound(dt);
        // Slow the course and combat together for sparse Direct readings. Audio,
        // animation, and the signal timeout still follow the wall clock.
        if (conn.mode === 'direct') {
            dt *= Math.min(1, GAME_TAKEOFF_BUDGET_MS / (GAME_TAKEOFF_MS + motionIntervalMs()));
        }
        // Short steps keep height and arrival in step when a slow frame covers a fast entity.
        const steps = Math.max(1, Math.ceil(dt / GAME_STEP_SECONDS));
        for (let step = 0; step < steps && game.phase === 'running'; step += 1) {
            gameUpdatePlayer(dt / steps);
            gameUpdateLevel(dt / steps);
        }
        gameUpdateCounters();
    }

    /* --------------------------------------------------------------- level */

    function gameAnchorX() {
        return game.player.x + game.player.size * 0.5;
    }

    function gameLevelSpeed() {
        return (game.width - gameAnchorX()) / GAME_LEAD_SECONDS;
    }

    function gameOrbEvents(start, lane, count) {
        return Array.from({ length: count }, (_, index) => ({
            type: 'orb', at: start + index * GAME_ORB_SPACING, lane
        }));
    }

    function gameStartCourse() {
        const level = gameLevel();
        game.timeline = [
            ...level.obstacles.map(([at, kind]) => ({ type: 'obstacle', at, kind })),
            ...level.watches.map(([at, hold]) => ({ type: 'watch', at, hold })),
            ...level.zones.map(([at, lane, hold]) => ({ type: 'zone', at, lane, hold })),
            ...level.orbs.flatMap(([at, lane, count]) => gameOrbEvents(at, lane, count))
        ];
        game.cues = [
            ...level.cues.map(([at, text, action]) => ({ at, text, action })),
            ...level.watches.map(([at]) => ({
                at: at - GAME_STOP_WARNING_SECONDS, text: 'Freeze: land before the red light', action: 'land'
            })),
            ...level.zones.map(([at, lane]) => (lane === 'low'
                ? { at: at - GAME_FLY_WARNING_SECONDS, text: 'Live floor: keep flying', action: 'fly' }
                : { at: at - GAME_STOP_WARNING_SECONDS, text: 'Storm cloud: stop and stay down', action: 'land' }))
        ].sort((left, right) => left.at - right.at);
    }

    function gameSpawnTimeline() {
        // Half a second of margin keeps wide obstacles from popping in at the edge.
        const horizon = game.levelTime + GAME_LEAD_SECONDS + 0.5;
        game.timeline = game.timeline.filter((event) => {
            if (event.at > horizon) return true;
            if (event.type === 'orb') gameAddOrb(event.lane);
            else if (event.type === 'obstacle') gameAddObstacle(event.kind);
            else gameAddLasting(event.type, event);
            game.entities.at(-1).at = event.at;
            return false;
        });
    }

    // A watch, a zone, or a beam: a hazard with a start and a duration.
    function gameAddLasting(kind, { at, hold, lane = 'high', warnAt }) {
        const warning = lane === 'high' ? GAME_STOP_WARNING_SECONDS : GAME_FLY_WARNING_SECONDS;
        const entity = { kind, at, hold, lane, warnAt: warnAt ?? at - warning, exposed: 0, x: 0, w: 0 };
        game.entities.push(entity);
        if (kind !== 'watch') Object.assign(entity, gameLaneBox(entity));
    }

    // The part of a lane that a zone or a beam fills.
    function gameLaneBox({ kind, lane, hold }) {
        const size = game.player.size;
        const h = size * (lane === 'high' ? 0.7 : 0.34);
        return {
            w: kind === 'zone' ? hold * gameLevelSpeed() : 0,
            h,
            y: lane === 'high' ? gameFlightY() + size * 0.1 : gameGroundY() - h
        };
    }

    function gameEntitySpeed(entity) {
        return entity.kind === 'wave'
            ? Math.max(game.player.size, gameBossLane().x - gameAnchorX()) / GAME_BOSS.travelSeconds
            : gameLevelSpeed();
    }

    function gameMoveLevelEntity(entity) {
        if (entity.kind === 'watch' || entity.kind === 'beam') return;
        const offset = entity.kind === 'orb' || entity.kind === 'zone' ? 0 : entity.w / 2;
        entity.x = gameAnchorX() + (entity.at - game.levelTime) * gameEntitySpeed(entity) - offset;
    }

    // Start and end of the time an entity shares with the player's column.
    function gameCrossing(entity, hitbox) {
        if (entity.hold) return [entity.at, entity.at + entity.hold];
        const speed = gameEntitySpeed(entity);
        const half = entity.kind === 'orb'
            ? (hitbox.w / 2 + entity.radius) / speed
            : Math.min(GAME_HAZARD_HALF_SECONDS, (hitbox.w + gameObstacleHitbox(entity).w) / 2 / speed);
        return [entity.at - half, entity.at + half];
    }

    // Covers the whole frame, so a fast entity cannot jump over the player between two frames.
    function gameCrossesPlayer(entity, hitbox, dt) {
        const [start, end] = gameCrossing(entity, hitbox);
        if (game.levelTime < start || game.levelTime - dt > end) return false;
        const box = entity.kind === 'orb'
            ? { y: entity.y - entity.radius, h: entity.radius * 2 }
            : gameObstacleHitbox(entity);
        return hitbox.y < box.y + box.h && hitbox.y + hitbox.h > box.y;
    }

    // The red light searches the air and ends above the head of a Spectre that has landed.
    function gameLightFloor() {
        return gameGroundY() - game.player.size * 1.25;
    }

    // A watch sees a Spectre that flies in its light.
    function gameWatchSees(watch, dt) {
        const open = game.levelTime >= watch.at && game.levelTime <= watch.at + watch.hold;
        const lit = gamePlayerHitbox().y < gameLightFloor();
        // A drop in movement pauses exposure. Only leaving the light clears it.
        if (!open || !lit) watch.exposed = 0;
        else if (game.flightActive) watch.exposed += dt;
        return watch.exposed > GAME_WATCH_GRACE_SECONDS;
    }

    function gameUpdateHazard(entity, hitbox, dt) {
        if (entity.warnAt <= game.levelTime && !entity.warned) {
            entity.warned = true;
            gamePlaySound(entity.lane === 'high' ? 'warn_high' : 'warn_low');
        }
        if (entity.kind === 'watch' ? gameWatchSees(entity, dt) : gameCrossesPlayer(entity, hitbox, dt)) {
            entity.touched = true;
            // A long hazard costs one life at most.
            entity.hurt ||= gameTakeHit();
        }
        if (game.phase === 'running' && game.levelTime > gameCrossing(entity, hitbox)[1]) {
            entity.resolved = true;
            if (game.boss) gameResolveAttack(entity);
        }
    }

    function gameIsGone(entity) {
        // The force field takes a dodged attack.
        if (entity.kind === 'beam' || entity.caught) return entity.resolved;
        // A drone needs a moment to leave.
        if (entity.kind === 'watch') return game.levelTime > entity.at + entity.hold + GAME_DRONE_SECONDS;
        return entity.collected || entity.x + (entity.kind === 'orb' ? entity.radius * 2 : entity.w) <= -24;
    }

    function gameUpdateLevel(dt) {
        game.levelTime += dt;
        game.safeTime = Math.max(0, game.safeTime - dt);
        game.hitFlash = Math.max(0, game.hitFlash - dt * 2);
        gameUpdateParticles(dt);
        if (game.stage === 'course') {
            game.distance += gameLevelSpeed() * dt / 45;
            gameUpdateCourseCues();
            if (game.levelTime >= gameLevel().bossAt) gameStartBoss();
        }
        gameUpdateStrikes();
        if (game.phase === 'running' && game.stage === 'boss') gameUpdateBoss(dt);
        if (game.phase !== 'running') return;
        gameSpawnTimeline();

        const hitbox = gamePlayerHitbox();
        for (const entity of game.entities) {
            gameMoveLevelEntity(entity);
            if (entity.kind === 'orb') gameUpdateLevelOrb(entity, hitbox, dt);
            else if (!entity.resolved) gameUpdateHazard(entity, hitbox, dt);
            if (game.phase !== 'running') return;
        }
        if (game.stage === 'boss') gameUpdateBossCue();
        game.entities = game.entities.filter((entity) => !gameIsGone(entity));
    }

    function gameUpdateCourseCues() {
        while (game.cues.length && game.cues[0].at <= game.levelTime) {
            const { text, action } = game.cues.shift();
            gameSetCue(text, action);
            game.cueUntil = game.levelTime + 2.6;
        }
        if (game.cue && game.levelTime >= game.cueUntil) gameSetCue('');
    }

    function gameUpdateLevelOrb(orb, hitbox, dt) {
        orb.phase += dt * 5;
        if (orb.missed) return;
        if (gameCrossesPlayer(orb, hitbox, dt)) {
            orb.collected = true;
            game.orbs += 1;
            game.orbsSeen += 1;
            game.score += GAME_ORB_POINTS * gameMultiplier();
            game.chain += 1;
            gameBurst(orb);
            gamePlaySound('orb');
        } else if (game.levelTime > gameCrossing(orb, hitbox)[1]) {
            orb.missed = true;
            game.orbsSeen += 1;
            game.chain = 0;
        }
    }

    function gameTakeHit() {
        if (game.safeTime > 0) return false;
        game.lives -= 1;
        game.hits += 1;
        game.chain = 0;
        game.safeTime = GAME_SAFE_SECONDS;
        game.hitFlash = 1;
        const { x, y, size } = game.player;
        gameBurst({ x: x + size / 2, y: y + size / 2 }, '#ff676d');
        if (game.lives === 0) {
            gameFinish();
        } else {
            gamePlaySound('hit');
            gameSet('.js-game-announcer', 'Hit. Lives left: ' + game.lives);
        }
        return true;
    }

    /* -------------------------------------------------------------- bosses */

    // [width, height, distance from the floor], in player sizes.
    const GAME_BOSS_SIZES = Object.freeze({
        router: [1.9, 1.15, 0.12], guardian: [1.7, 1.95, 0.08], microwave: [2.2, 1.45, 0.12]
    });

    // Keep wave speed and collision windows independent of image loading and hover motion.
    function gameBossLane() {
        const size = game.player.size;
        const [w, h, lift] = GAME_BOSS_SIZES[game.boss?.phase.look || 'router'].map((value) => value * size);
        return { x: Math.min(game.width - w - 8, game.width * 0.8), y: gameGroundY() - h - lift, w, h };
    }

    // Each tile has a different baseline and launch points, expressed as fractions of its side.
    const GAME_BOSS_ART = Object.freeze({
        router:    { tile: 0, base: 0.92, high: [0.287, 0.175], low: [0.17, 0.81] },
        guardian:  { tile: 1, base: 1.03, high: [0.475, 0.472], low: [0.28, 0.74] },
        microwave: { tile: 2, base: 0.95, high: [0.35, 0.58], low: [0.21, 0.88] },
        glitch:    { tile: 3, base: 1.04, high: [0.475, 0.48], low: [0.24, 0.79], horn: [0.32, 0.06] }
    });

    // Reserve drawing space behind the Glitch without changing wave travel or hitboxes.
    function gameCageWidth() {
        return Math.min(gameRoseSize() / GAME_CAGE_GHOST_SCALE, game.width * 0.28);
    }

    function gameBossBox() {
        const lane = gameBossLane();
        const playerEdge = game.player.x + game.player.size + 4;
        const cage = gameLevel().boss === 'glitch' ? gameCageWidth() : 0;
        const right = game.width - 8 - cage;
        const available = Math.max(32, right - playerEdge);
        if (!gameImageReady(gameBossImage)) {
            if (cage) lane.w = Math.min(lane.w, available);
            lane.x = Math.min(lane.x, right - lane.w);
            return lane;
        }
        const art = GAME_BOSS_ART[gameLevel().boss];
        const space = Math.max(70, gameGroundY() - game.headroom - 36);
        const side = Math.min(game.height * 0.44, game.width * 0.36, space / art.base, available, 260);
        const hover = art.base > 1 ? Math.sin(game.elapsed * 2.4) * side * 0.024 : 0;
        const x = Math.min(right - side, Math.max(playerEdge, lane.x + (lane.w - side) / 2));
        return { x, y: gameGroundY() - side * art.base + hover, w: side, h: side, art };
    }

    function gameBossPort(box, lane) {
        const fromHorn = lane === 'high' && box.art.horn && game.boss.phase.look === 'router';
        const [u, v] = fromHorn ? box.art.horn : box.art[lane];
        return { x: box.x + box.w * u, y: box.y + box.h * v };
    }

    function gameWaveBox(lane) {
        const size = game.player.size;
        const h = size * 0.62;
        return {
            w: size * 0.42,
            h,
            y: lane === 'high' ? gameFlightY() + size * 0.1 : gameGroundY() - h
        };
    }

    // Tip of one of the three antennas, relative to the center of the Router.
    function gameAntennaTip(index) {
        const { w, h } = gameBossBox();
        const size = game.player.size;
        const offset = (index - 1) * 0.36;
        return { x: offset * (w + size * 0.3), y: -h / 2 - size * (index === 1 ? 0.92 : 0.76) };
    }

    // A wave leaves the front antenna or the base, grows, and settles in its lane well before
    // it reaches the player. Only the drawing moves: collisions use the lane and arrival time.
    function gameWaveView(wave) {
        const box = gameBossBox();
        const lane = { x: wave.x + wave.w / 2, y: wave.y + wave.h / 2 };
        let origin;
        if (box.art) origin = gameBossPort(box, wave.lane);
        else if (wave.lane === 'high') {
            const tip = gameAntennaTip(0);
            origin = { x: box.x + box.w / 2 + tip.x, y: box.y + box.h / 2 + tip.y };
        } else origin = { x: box.x + box.w * 0.15, y: box.y + box.h * 0.83 };
        const flown = Math.max(0, 1 - (wave.at - game.levelTime) / GAME_BOSS.travelSeconds);
        const settled = Math.min(1, flown / GAME_WAVE_SETTLE);
        const remaining = (1 - settled) ** 2;
        return {
            // The cage can push the visible port closer to the player than the collision lane starts.
            x: flown < 1 ? origin.x + (gameAnchorX() - origin.x) * flown : lane.x,
            y: lane.y + (origin.y - lane.y) * remaining,
            scale: 1 - 0.75 * remaining
        };
    }

    function gameStartBoss() {
        game.stage = 'boss';
        const { track } = gameAudio;
        if (track?.source) {
            gameRememberMusicPosition(track);
            track.source.playbackRate.value = GAME_BOSS_MUSIC_RATE;
        }
        game.levelTime = Math.max(game.levelTime, gameLevel().bossAt);
        const { score, orbs, orbsSeen, hits, distance, levelTime } = game;
        game.checkpoint = { score, orbs, orbsSeen, hits, distance, levelTime };
        game.boss = { index: -1, hurt: 0, entered: 0 };
        gameNextPhase();
    }

    function gameNextPhase() {
        const { boss } = game;
        boss.index += 1;
        boss.phase = gameBoss().phases[boss.index];
        boss.health = boss.phase.health;
        boss.shownHealth = boss.health;
        boss.round = 0;
        game.strikes = [];
        gameClearAttacks();
        gameSetCue(boss.phase.cue);
        gameStartRound(game.levelTime + GAME_BOSS.introSeconds);
    }

    function gameClearAttacks() {
        const { boss } = game;
        boss.waves = [];
        boss.charge = null;
        game.timeline = [];
        game.entities = game.entities.filter((entity) => {
            if (entity.kind === 'orb') return true;
            entity.resolved = true;
            if (entity.kind === 'wave') gameBurst(gameWaveView(entity));
            return false;
        });
    }

    function gameStartRound(startAt) {
        const { boss } = game;
        const { rule, rounds } = boss.phase;
        const round = rounds[Math.min(boss.round, rounds.length - 1)];
        Object.assign(boss, {
            current: round, round: boss.round + 1, startAt, energy: 0, filling: false
        });
        if (rule === 'waves') {
            const lastAt = gameScheduleWaves(round, startAt);
            boss.nextRoundAt = lastAt + GAME_BOSS.roundPauseSeconds;
            return;
        }
        game.timeline.push(...gameOrbEvents(startAt + 1.6, 'high', 4));
        if (rule === 'watch') {
            // The last wave has passed when the call to freeze comes.
            boss.freezeAt = gameScheduleWaves(round, startAt) + GAME_HAZARD_HALF_SECONDS + 0.1;
            gameAddLasting('watch', { at: boss.freezeAt + GAME_STOP_WARNING_SECONDS, hold: round.hold });
        } else {
            // The wave catches a player who never moves.
            boss.waves = [{ at: startAt + GAME_BOSS.floorWaveSeconds, lane: 'low' }];
            boss.filling = true;
        }
    }

    function gameScheduleWaves(round, startAt) {
        const { boss } = game;
        let at = startAt + GAME_BOSS.chargeSeconds + GAME_BOSS.travelSeconds;
        let previous = '';
        boss.waves = Array.from(round.waves, (letter) => {
            if (previous) at += letter === previous ? round.repeat : letter === 'H' ? round.descend : round.climb;
            previous = letter;
            return { at, lane: letter === 'H' ? 'high' : 'low' };
        });
        return at;
    }

    function gameUpdateBoss(dt) {
        const { boss } = game;
        boss.entered = Math.min(1, boss.entered + dt / 1.2);
        boss.hurt = Math.max(0, boss.hurt - dt * 2.5);
        // The bar follows the damage slowly, so each blow stays visible for a moment.
        boss.shownHealth = Math.max(boss.health, boss.shownHealth - dt * 1.6);
        if (boss.charge) {
            const launchAt = boss.charge.at - GAME_BOSS.travelSeconds;
            boss.charge.progress = Math.min(1, 1 - (launchAt - game.levelTime) / GAME_BOSS.chargeSeconds);
            if (game.levelTime >= launchAt) {
                const { at, lane } = boss.charge;
                game.entities.push({ kind: 'wave', lane, at, x: 0, ...gameWaveBox(lane) });
                boss.charge = null;
            }
        }
        const next = boss.waves[0];
        if (next && game.levelTime >= next.at - GAME_BOSS.travelSeconds - GAME_BOSS.chargeSeconds) {
            boss.charge = { ...boss.waves.shift(), progress: 0 };
            if (boss.filling) boss.waves.push({ at: next.at + GAME_BOSS.floorWaveGapSeconds, lane: 'low' });
            gamePlaySound(next.lane === 'high' ? 'warn_high' : 'warn_low');
        }
        boss.fed = gameBossTakesMotion();
        if (boss.fed) gameFeedBoss(dt);
    }

    // Movement heats the Microwave. It does nothing to the other bosses.
    function gameBossTakesMotion() {
        const { boss } = game;
        return boss.filling && game.flightActive && game.levelTime >= boss.startAt;
    }

    // A short drop in the movement score only delays the next step. It never empties the boss.
    function gameFeedBoss(dt) {
        const { boss } = game;
        boss.energy += dt;
        if (boss.energy >= boss.current.seconds) gameOverload();
    }

    // The boss swallows its own waves, so nothing on the floor forces the player to keep flying.
    function gameOverload() {
        const { boss } = game;
        boss.filling = false;
        gameClearAttacks();
        gamePlaySound('dodge');
        let endAt = game.levelTime;
        Array.from(boss.current.beams, (letter, index) => {
            const lane = letter === 'H' ? 'high' : 'low';
            const at = endAt + (lane === 'low' ? GAME_BOSS.beamClimbSeconds
                : index ? GAME_BOSS.beamDescendSeconds : GAME_STOP_WARNING_SECONDS);
            gameAddLasting('beam', { at, hold: GAME_BOSS.beamSeconds, lane, warnAt: endAt });
            endAt = at + GAME_BOSS.beamSeconds;
        });
    }

    function gameNextBeam() {
        return game.entities.find((entity) => entity.kind === 'beam' && !entity.resolved);
    }

    // The next attack can already charge while the last one arrives. The text names the action
    // needed now, and the lights and sounds give the early warning.
    function gameUpdateBossCue() {
        const { boss } = game;
        if (game.levelTime < boss.startAt) return;
        if (boss.phase.rule === 'watch' && game.levelTime >= boss.freezeAt) {
            gameSetCue('The eye opens: freeze', 'land');
        } else if (boss.phase.rule === 'overload') {
            const beam = gameNextBeam();
            if (boss.filling) gameSetCue('Keep moving to overload it', 'fly');
            else if (beam?.lane === 'high') gameSetCue('High discharge: stop and stay down', 'land');
            else if (beam) gameSetCue('Floor discharge: fly', 'fly');
        } else {
            const active = game.entities.find((entity) => entity.kind === 'wave' && !entity.resolved) || boss.charge;
            if (active?.lane === 'high') gameSetCue('High wave: stay down', 'land');
            else if (active) gameSetCue('Low wave: fly', 'fly');
            else if (boss.phase.rule === 'watch') gameSetCue('Eye closed: get ready to fly');
        }
    }

    // The Spectre catches an attack that it dodged, and throws it back at the boss.
    function gameCatchAttack(entity) {
        const { player } = game;
        const { x, y } = entity.kind === 'wave' ? gameWaveView(entity)
            : { x: player.x, y: entity.y + entity.h / 2 };
        entity.caught = true;
        game.strikes.push({ at: game.levelTime, kind: entity.kind, lane: entity.lane, x, y });
        gamePlaySound('force');
    }

    function gameUpdateStrikes() {
        const [strike] = game.strikes;
        if (!strike || game.levelTime < strike.at + GAME_GRAB_SECONDS + GAME_THROW_SECONDS) return;
        game.strikes.shift();
        gameLandStrike(strike);
    }

    function gameLandStrike(strike) {
        const { boss } = game;
        if (boss.phase.rule !== 'overload' || strike.kind === 'beam') {
            gameDamageBoss();
            return;
        }
        // Only its own discharges hurt the Microwave. A returned wave heats it instead.
        gameShakeBoss();
        if (boss.filling) gameFeedBoss(1);
    }

    function gameShakeBoss() {
        const box = gameBossBox();
        game.boss.hurt = 1;
        gamePlaySound('strike');
        gameBurst({ x: box.x + box.w * 0.3, y: box.y + box.h * 0.4 }, `rgb(${GAME_FORCE_COLOR})`);
    }

    function gameResolveAttack(entity) {
        const { boss } = game;
        if (entity.kind === 'watch') {
            gameStartRound(game.levelTime + 0.4);
            return;
        }
        if (!entity.touched) gameCatchAttack(entity);
        const rule = entity.kind === 'beam' ? 'overload' : 'waves';
        if (boss.phase.rule !== rule) return;
        if (rule === 'overload') {
            if (!gameNextBeam()) gameStartRound(game.levelTime + 1);
            return;
        }
        if (boss.charge || boss.waves.length || game.entities.some((other) => (
            other.kind === 'wave' && !other.resolved
        ))) return;
        // On narrow screens the bonus orbs can reach the player before the winning strike lands.
        if (boss.index + 1 === gameBoss().phases.length && game.strikes.length >= boss.health) {
            gameSetCue('');
            return;
        }
        game.timeline.push(...gameOrbEvents(entity.at + 1.4, 'high', 3));
        gameSetCue('Rest, or fly for a longer chain');
        gameStartRound(boss.nextRoundAt);
    }

    function gameDamageBoss() {
        const { boss } = game;
        boss.health -= 1;
        game.score += GAME_DAMAGE_POINTS;
        gameShakeBoss();
        if (boss.health > 0) return;
        if (boss.index + 1 < gameBoss().phases.length) gameNextPhase();
        else gameDefeatBoss();
    }

    function gameDefeatBoss() {
        const box = gameBossBox();
        // The ending stops the combat clock before the last damage trail can drain.
        game.boss.shownHealth = 0;
        gameClearAttacks();
        game.entities = [];
        game.won = true;
        game.score += GAME_BOSS_POINTS + game.lives * GAME_LIFE_POINTS;
        for (let i = 0; i < 4; i += 1) {
            gameBurst({ x: box.x + box.w * (0.2 + i * 0.2), y: box.y + box.h * (i % 2 ? 0.3 : 0.7) });
        }
        // Save before the ending animation so leaving during the rescue cannot lose a win.
        gameFinish();
    }

    function gameUpdateEnding(dt) {
        const rescue = gameRescuing();
        game.ending += dt;
        gameUpdateParticles(dt);
        if (rescue) {
            if (game.ending >= GAME_RESCUE_SECONDS) gameShowRescueResult();
            else if (game.ending >= GAME_CAGE_OPENS_AT) gameSetCue('Rose is free!');
        }
        if (game.won) return;
        game.safeTime = Math.max(0, game.safeTime - dt);
        const floor = gameGroundY() - game.player.size;
        game.player.y += (floor - game.player.y) * (1 - Math.exp(-dt / 0.25));
    }

    function gameShowRescueResult() {
        game.ending = GAME_RESCUE_SECONDS;
        gameSetCue('');
        gameSetPhase('done', 'ROSE RESCUED');
        if (document.activeElement === $('.js-game-secondary')) $('.js-game-start').focus({ preventScroll: true });
    }

    function gameDrawWave(ctx, wave) {
        const view = gameWaveView(wave);
        ctx.save();
        ctx.translate(view.x, view.y);
        ctx.scale(view.scale, view.scale);
        gameDrawWaveArcs(ctx, wave, wave.lane === 'high' ? '#ffb27a' : '#ff767c');
        ctx.restore();
    }

    function gameDrawWaveArcs(ctx, wave, color) {
        ctx.save();
        ctx.scale(wave.w / 12, wave.h / 16);
        // The tall leading edge points toward the target, even on a return throw.
        for (let i = 0; i < 3; i += 1) {
            const x = -6 + 4 * i;
            const half = 3 - i;
            ctx.globalAlpha = 1 - i * 0.18;
            ctx.fillStyle = color;
            ctx.shadowColor = '#230f25';
            ctx.shadowBlur = 4;
            ctx.beginPath();
            ctx.rect(x, -half, 2, 2 * half);
            ctx.rect(x + 1, -half - 2, 2, 2);
            ctx.rect(x + 1, half, 2, 2);
            ctx.rect(x + 2, -half - 4, 2, 2);
            ctx.rect(x + 2, half + 2, 2, 2);
            ctx.fill();
            ctx.shadowBlur = 0;
            ctx.fillStyle = '#fff3e4';
            ctx.fillRect(x, -half, 1, 2 * half);
        }
        ctx.restore();
    }

    function gameDrawBoss(ctx, box, fall) {
        const { boss } = game;
        const size = game.player.size;
        const draw = { router: gameDrawRouter, guardian: gameDrawGuardian, microwave: gameDrawMicrowave }[boss.phase.look];
        ctx.save();
        // A blow pushes the boss back.
        const recoil = boss.hurt ** 2;
        const shiver = boss.fed && game.phase === 'running' ? Math.sin(game.elapsed * 38) * size * 0.025 : 0;
        ctx.translate(box.x + box.w / 2 + shiver + recoil * size * 0.16, box.y + box.h / 2 + fall * size * 0.3);
        ctx.rotate(fall * 0.3 + recoil * 0.06);
        ctx.globalAlpha = 1 - fall * (gameLevel().boss === 'glitch' ? 1 : 0.75);
        if (box.art) gameDrawBossSprite(ctx, box);
        else if (gameLevel().boss === 'glitch') gameDrawGlitch(ctx, box, draw);
        else draw(ctx, box);
        ctx.restore();
        if (boss.fed && ['running', 'paused'].includes(game.phase)) gameDrawGrip(ctx, box);
    }

    // Draw the tile and its moving parts in the same 100-unit coordinate system.
    function gameDrawBossSprite(ctx, { art, w }) {
        const { boss } = game;
        const glitch = gameLevel().boss === 'glitch';
        const tile = gameBossImage.naturalWidth / 2;
        ctx.scale(w / 100, w / 100);
        ctx.translate(-50, -50);
        ctx.fillStyle = 'rgba(5, 6, 20, .58)';
        ctx.beginPath();
        ctx.ellipse(50, art.base * 100, 44, 4, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(gameBossImage, art.tile % 2 * tile, Math.floor(art.tile / 2) * tile, tile, tile, 0, 0, 100, 100);

        if (glitch) {
            // Fragments take on the color of the boss being copied.
            ctx.fillStyle = { router: '#ffcb81', guardian: '#74efdc', microwave: '#c6acff' }[boss.phase.look];
            for (let i = 0; i < 8; i++) {
                const drift = Math.sin(game.elapsed * 3 + i * 4);
                ctx.fillRect((i % 2 ? 91 : 4) + 5 * drift, 32 + 7 * i, 5 + drift * 3, 1.8);
            }
        }
        if (boss.phase.look === 'guardian') gameDrawShutter(ctx, art, glitch);
        if (boss.phase.look === 'microwave') gameDrawHeat(ctx, glitch);

        const { charge } = boss;
        const beam = gameNextBeam();
        const low = charge?.lane === 'low' ? charge.progress : beam?.lane === 'low' ? gameWarning(beam) : 0;
        ctx.shadowBlur = 12;
        if (low) {
            ctx.shadowColor = '#ff344c';
            ctx.fillStyle = '#ff767c';
            for (let i = 0; i < 5 * low; i++) ctx.fillRect(65 - i * 9, art.low[1] * 100, 6, 4);
        }
        if (charge?.lane === 'high') {
            ctx.shadowColor = '#ff892b';
            ctx.fillStyle = '#fff6a0';
            const radius = 2 + charge.progress * 4;
            const tips = glitch ? [[32, 6], [65, 6]] : [[28.7, 17.5], [50.7, 8], [73.9, 17.5]];
            for (const [x, y] of tips) {
                ctx.beginPath();
                ctx.arc(x, y, radius, 0, Math.PI * 2);
                ctx.fill();
            }
        }
    }

    // The light and the shutter share the center of the lens, even on the Glitch's screen.
    function gameDrawShutter(ctx, art, glitch) {
        const watch = game.entities.find((entity) => entity.kind === 'watch' && !entity.resolved);
        const warning = watch ? gameWarning(watch) : 0;
        ctx.save();
        ctx.translate(art.high[0] * 100, art.high[1] * 100);
        if (glitch) {
            ctx.fillStyle = '#15091f';
            ctx.fillRect(-21, -13, 42, 26);
            ctx.fillStyle = '#ff244e';
            ctx.beginPath();
            ctx.arc(0, 0, 10, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#fff';
            ctx.fillRect(-5, -6, 5, 5);
        }
        ctx.beginPath();
        ctx.arc(0, 0, 10, 0, Math.PI * 2);
        ctx.clip();
        const gap = warning === 1 ? 10 : warning * 6;
        ctx.fillStyle = '#101a32';
        ctx.fillRect(-10, -10, 20, 10 - gap);
        ctx.fillRect(-10, gap, 20, 10 - gap);
        ctx.fillStyle = warning ? '#ff676d' : '#74efdc';
        ctx.fillRect(-10, -gap - 1.4, 20, 1.4);
        ctx.fillRect(-10, gap, 20, 1.4);
        ctx.restore();
    }

    function gameDrawHeat(ctx, glitch) {
        const { boss } = game;
        const heat = boss.filling ? Math.min(1, boss.energy / boss.current.seconds) : gameNextBeam() ? 1 : 0;
        const [x, y, w, h] = glitch ? [26, 34, 43, 27] : [20, 45, 31, 27];
        ctx.fillStyle = 'rgba(255, 104, 20, .42)';
        ctx.fillRect(x, y + h * (1 - heat), w, h * heat);
        ctx.fillStyle = '#fff09a';
        if (heat) ctx.fillRect(x, y + h * (1 - heat), w, 1.5);
        ctx.fillStyle = '#070916';
        ctx.fillRect(58, y - 4, 16, 13);
        ctx.font = 'bold 12px monospace';
        ctx.textAlign = 'center';
        ctx.fillStyle = '#bdff68';
        ctx.fillText(boss.filling ? String(Math.ceil(boss.current.seconds - boss.energy)) : '0', 66, y + 6);
    }

    // The plate follows the boss, but stays level through recoil and vibration.
    function gameDrawBossHealth(ctx, box, alpha) {
        const { boss } = game;
        const { name, phases } = gameBoss();
        const total = phases.reduce((sum, phase) => sum + phase.health, 0);
        const future = phases.reduce((sum, phase, i) => i > boss.index ? sum + phase.health : sum, 0);
        const remaining = boss.health + future;
        const shown = boss.shownHealth + future;
        // On very narrow screens the fallback artwork can extend into the player's column.
        const playerEdge = Math.ceil(game.player.x + game.player.size) + 4;
        const width = Math.floor(Math.min(180, box.w, game.width - playerEdge - 4));
        const height = Math.max(5, Math.min(8, Math.round(width * 0.055)));
        const font = Math.max(10, Math.min(13, Math.round(width * 0.095)));
        const plateHeight = font + height + 8;
        const left = Math.max(playerEdge, Math.round(box.x + (box.w - width) / 2));
        // The fallback Router's antennas extend above its body.
        const antenna = !box.art && boss.phase.look === 'router' ? game.player.size * 1.08 : 0;
        const top = Math.max(Math.ceil(game.headroom), Math.floor(box.y - antenna - plateHeight - 4));
        const chars = name.length + 2 + String(total).length * 2;
        const prefix = width >= chars * font * 0.61 + 6 ? name.toUpperCase() + ' ' : '';
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = 'rgba(7, 9, 24, .94)';
        ctx.fillRect(left, top, width, plateHeight);
        ctx.font = `bold ${font}px monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = '#fff';
        ctx.fillText(prefix + remaining + '/' + total, left + width / 2, top + 3 + font / 2);

        // The same row drains from right to left across all phases.
        const step = (width - 5) / total;
        const row = top + font + 5;
        const start = left + 3;
        for (let i = 0; i < total; i++) {
            const at = Math.round(start + i * step);
            const cell = Math.max(1, Math.round(start + (i + 1) * step) - at - 1);
            ctx.fillStyle = i < remaining ? '#ff676d' : '#383953';
            ctx.fillRect(at, row, cell, height);
            if (i >= remaining && i < shown) {
                ctx.fillStyle = '#ffe3e4';
                ctx.fillRect(at, row, cell * Math.min(1, shown - i), height);
            }
        }
        ctx.restore();
    }

    // Where a caught attack is: first on a curve around the Spectre, then on its way to the boss.
    function gameStrikeView(strike) {
        const { x, y, size } = game.player;
        const age = game.levelTime - strike.at;
        const held = { x: x + size * 1.75, y: y + size * 0.45 };
        const grab = Math.max(0, Math.min(1, age / GAME_GRAB_SECONDS));
        const thrown = Math.max(0, Math.min(1, (age - GAME_GRAB_SECONDS) / GAME_THROW_SECONDS));
        const pull = 1 - (1 - grab) ** 2;
        const bend = { x: x + size * 0.5, y: held.y + size * (strike.lane === 'high' ? -1.5 : 1.3) };
        const curve = (axis) => (1 - pull) ** 2 * strike[axis] + 2 * pull * (1 - pull) * bend[axis] + pull ** 2 * held[axis];
        const box = gameBossBox();
        const target = { x: box.x + box.w * 0.25, y: box.y + box.h * 0.4 };
        const flown = thrown ** 2;
        return {
            x: curve('x') + (target.x - held.x) * flown,
            y: curve('y') + (target.y - held.y) * flown,
            angle: thrown ? Math.atan2(target.y - held.y, target.x - held.x) : 0,
            grab, thrown
        };
    }

    // The Spectre stops a dodged attack with a force field, turns it around, and pushes it back.
    function gameDrawStrike(ctx, strike) {
        const { size, x, y } = game.player;
        const view = gameStrikeView(strike);
        const center = { x: x + size * 0.5, y: y + size * 0.5 };
        const fade = 1 - view.thrown;
        const color = (alpha) => `rgba(${GAME_FORCE_COLOR}, ${alpha})`;
        gameDrawForceField(ctx, center.x, center.y, size * 1.05, view.grab * fade);

        ctx.save();
        ctx.lineCap = 'round';
        ctx.shadowColor = color(1);
        ctx.shadowBlur = 10;
        // Threads of force hold the attack until it leaves.
        if (view.thrown === 0) {
            ctx.lineWidth = Math.max(1, size * 0.035);
            [-1, 0, 1].forEach((side) => {
                const sway = side * size * 0.5 + Math.sin(game.elapsed * 14 + side * 2) * size * 0.12;
                ctx.strokeStyle = color(0.65 * view.grab);
                ctx.beginPath();
                ctx.moveTo(center.x, center.y);
                ctx.quadraticCurveTo((center.x + view.x) / 2, (center.y + view.y) / 2 + sway, view.x, view.y);
                ctx.stroke();
            });
        } else {
            // The push spreads from the Spectre toward the boss.
            ctx.translate(center.x, center.y);
            ctx.rotate(view.angle);
            for (let i = 0; i < 4; i += 1) {
                const radius = size * (0.9 + view.thrown * 4 - i * 0.5);
                if (radius < size * 0.6) continue;
                ctx.strokeStyle = color(0.6 * fade * (1 - i * 0.2));
                ctx.lineWidth = Math.max(2, size * 0.08);
                ctx.beginPath();
                ctx.arc(0, 0, radius, -0.42, 0.42);
                ctx.stroke();
            }
        }
        ctx.restore();

        ctx.save();
        ctx.translate(view.x, view.y);
        ctx.rotate(view.angle);
        gameDrawForceField(ctx, 0, 0, size * 0.6, 0.4 + 0.6 * view.grab);
        // Seen edge-on halfway through the grab, the attack turns to face the boss.
        const turn = Math.cos(view.grab * Math.PI);
        const mix = [255, 118, 124].map((from, index) => (
            Math.round(from + (GAME_FORCE_COLOR.split(', ')[index] - from) * view.grab)
        )).join(', ');
        if (strike.kind === 'wave') {
            const wave = gameWaveBox(strike.lane);
            ctx.scale(turn, 1);
            ctx.translate(-wave.w * 0.8, 0);
            gameDrawWaveArcs(ctx, wave, `rgb(${mix})`);
        } else {
            gameDrawSpark(ctx, size * 0.34, `rgb(${mix})`);
        }
        ctx.restore();
    }

    // A captured discharge, rolled into a ball.
    function gameDrawSpark(ctx, radius, color) {
        ctx.save();
        ctx.scale(radius / 6, radius / 6);
        ctx.fillStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = 8;
        ctx.fillRect(-3, -3, 6, 6);
        ctx.shadowBlur = 0;
        for (let i = 0; i < 4; i += 1) {
            const angle = game.elapsed * 1.6 + i * Math.PI / 2;
            ctx.fillRect(Math.round(Math.cos(angle) * 5) - 1, Math.round(Math.sin(angle) * 5) - 1, 2, 2);
        }
        ctx.fillStyle = '#fff3e4';
        ctx.fillRect(-1, -4, 2, 8);
        ctx.fillRect(-4, -1, 8, 2);
        ctx.restore();
    }

    // A clear bubble with a bright rim, and rings that close in on what it holds.
    function gameDrawForceField(ctx, x, y, radius, strength) {
        if (strength <= 0) return;
        const color = (alpha) => `rgba(${GAME_FORCE_COLOR}, ${alpha * strength})`;
        ctx.save();
        ctx.translate(x, y);
        const field = ctx.createRadialGradient(0, 0, radius * 0.3, 0, 0, radius);
        field.addColorStop(0, color(0));
        field.addColorStop(0.75, color(0.12));
        field.addColorStop(1, color(0.42));
        ctx.fillStyle = field;
        ctx.beginPath();
        ctx.arc(0, 0, radius, 0, Math.PI * 2);
        ctx.fill();
        for (let i = 0; i < 2; i += 1) {
            const step = (game.elapsed * 1.4 + i / 2) % 1;
            ctx.strokeStyle = color(0.6 * step * (1 - step) * 4);
            ctx.lineWidth = Math.max(1, radius * 0.04);
            ctx.beginPath();
            ctx.arc(0, 0, radius * (1.25 - step * 0.6), 0, Math.PI * 2);
            ctx.stroke();
        }
        ctx.restore();
    }

    // The Glitch wears the shape of another boss, cut into strips that never line up.
    function gameDrawGlitch(ctx, box, draw) {
        const size = game.player.size;
        const alpha = ctx.globalAlpha;
        [['#ff4fd8', -1], ['#4ff0ff', 1]].forEach(([color, side]) => {
            ctx.globalAlpha = alpha * 0.4;
            ctx.fillStyle = color;
            const drift = size * (0.12 + 0.05 * Math.sin(game.elapsed * 2.3 + side));
            gameRoundedRect(ctx, side * drift - box.w / 2, -box.h / 2, box.w, box.h, size * 0.2);
            ctx.fill();
        });
        ctx.globalAlpha = alpha;
        const strips = 6;
        const top = -box.h / 2 - size;
        const height = (box.h + size * 1.2) / strips;
        for (let i = 0; i < strips; i += 1) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(-box.w, top + i * height, box.w * 2, height + 0.5);
            ctx.clip();
            ctx.translate(Math.sin(game.elapsed * 1.9 + i * 2.4) * size * 0.1, 0);
            draw(ctx, box);
            ctx.restore();
        }
        for (let i = 0; i < 5; i += 1) {
            ctx.fillStyle = i % 2 ? '#ff4fd8' : '#4ff0ff';
            ctx.globalAlpha = alpha * 0.7;
            const x = Math.sin(game.elapsed * (0.7 + i * 0.13) + i * 1.7) * box.w * 0.55;
            ctx.fillRect(x, -box.h / 2 + box.h * ((i * 0.23 + 0.08) % 1), size * (0.2 + (i % 3) * 0.12), 3);
        }
        ctx.globalAlpha = alpha;
    }

    // Movement is the grip of the Spectre: the same field surrounds it and squeezes the boss.
    function gameDrawGrip(ctx, box) {
        const { x, y, size } = game.player;
        gameDrawForceField(ctx, x + size * 0.5, y + size * 0.5, size * 0.95, 0.7);
        gameDrawForceField(ctx, box.x + box.w * 0.5, box.y + box.h * 0.45, Math.max(box.w, box.h) * 0.72, 1);
    }


    function gameDrawBossBody(ctx, box, radius) {
        const { boss } = game;
        const [left, top] = [-box.w / 2, -box.h / 2];
        const body = ctx.createLinearGradient(0, top, 0, -top);
        body.addColorStop(0, boss.hurt ? '#8fa1ff' : '#4a5899');
        body.addColorStop(1, '#141a38');
        ctx.fillStyle = body;
        ctx.shadowColor = 'rgba(255, 103, 109, .5)';
        ctx.shadowBlur = 16;
        gameRoundedRect(ctx, left, top, box.w, box.h, radius);
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.strokeStyle = '#98a8ff';
        ctx.lineWidth = 1.5;
        gameRoundedRect(ctx, left + 1, top + 1, box.w - 2, box.h - 2, radius);
        ctx.stroke();
    }

    // Slanted eyes look at the player.
    function gameDrawBossEyes(ctx, x, y, gap, radius, color = '#ff676d') {
        ctx.fillStyle = color;
        ctx.shadowColor = '#ff676d';
        ctx.shadowBlur = 10;
        [-1, 1].forEach((side) => {
            const eyeX = x + side * gap;
            ctx.beginPath();
            ctx.moveTo(eyeX - radius, y - side * -radius * 0.65);
            ctx.lineTo(eyeX + radius, y - side * radius * 0.65);
            ctx.lineTo(eyeX + radius * 0.8, y + radius * 0.8);
            ctx.lineTo(eyeX - radius * 0.8, y + radius * 0.8);
            ctx.closePath();
            ctx.fill();
        });
        ctx.shadowBlur = 0;
    }

    // Lights along the base announce a floor attack.
    function gameDrawBossLights(ctx, box) {
        const { charge } = game.boss;
        const size = game.player.size;
        const beam = gameNextBeam();
        const glow = charge?.lane === 'low' ? charge.progress : beam?.lane === 'low' ? gameWarning(beam) : 0;
        for (let i = 0; i < 5; i += 1) {
            const lit = glow > i / 5;
            ctx.fillStyle = lit ? '#ff767c' : '#5ce7e4';
            ctx.shadowColor = ctx.fillStyle;
            ctx.shadowBlur = lit ? 14 : 4;
            ctx.beginPath();
            ctx.arc(box.w * (0.32 - i * 0.16), box.h / 2 - size * 0.18, size * (lit ? 0.075 : 0.045), 0, Math.PI * 2);
            ctx.fill();
        }
        ctx.shadowBlur = 0;
    }

    // From 0, when the warning starts, to 1, when the hazard does.
    function gameWarning({ at, warnAt }) {
        return Math.max(0, Math.min(1, (game.levelTime - warnAt) / (at - warnAt)));
    }

    function gameEye() {
        const box = gameBossBox();
        if (box.art) return { ...gameBossPort(box, 'high'), radius: box.w * 0.1 };
        return { x: box.x + box.w * 0.46, y: box.y + box.h * 0.38, radius: game.player.size * 0.52 };
    }

    // The eyelid rises during the warning, but the eye sees only once it is fully open.
    function gameDrawGuardian(ctx, box) {
        const size = game.player.size;
        const watch = game.entities.find((entity) => entity.kind === 'watch');
        const warning = watch && !watch.resolved ? gameWarning(watch) : 0;
        const open = warning === 1;
        const radius = size * 0.52;
        const x = -box.w * 0.04;
        const y = -box.h * 0.12;
        gameDrawBossBody(ctx, box, size * 0.7);
        ctx.fillStyle = '#070914';
        ctx.beginPath();
        ctx.arc(x, y, radius * 1.16, 0, Math.PI * 2);
        ctx.fill();
        const color = warning ? '#ff676d' : '#7f90dc';
        ctx.strokeStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = warning ? 18 : 0;
        ctx.lineCap = 'round';
        ctx.lineWidth = Math.max(3, size * 0.08);
        const lift = open ? 1 : warning * 0.6;
        if (lift > 0) {
            ctx.fillStyle = '#ffe3e4';
            ctx.beginPath();
            ctx.ellipse(x, y, radius, Math.max(1, radius * lift), 0, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(x - radius * 0.28, y, radius * 0.46 * lift, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#12060a';
            ctx.beginPath();
            ctx.arc(x - radius * 0.34, y, radius * 0.2 * lift, 0, Math.PI * 2);
            ctx.fill();
        } else {
            ctx.beginPath();
            ctx.arc(x, y - radius * 0.5, radius, Math.PI * 0.18, Math.PI * 0.82);
            ctx.stroke();
        }
        ctx.shadowBlur = 0;
        gameDrawBossLights(ctx, box);
    }

    function gameDrawMicrowave(ctx, box) {
        const { boss } = game;
        const size = game.player.size;
        const left = -box.w / 2;
        const top = -box.h / 2;
        const beam = gameNextBeam();
        const heat = boss.filling ? Math.min(1, boss.energy / boss.current.seconds) : beam ? 1 : 0;
        gameDrawBossBody(ctx, box, size * 0.14);

        const door = { x: left + box.w * 0.07, y: top + box.h * 0.12, w: box.w * 0.62, h: box.h * 0.6 };
        ctx.fillStyle = '#0a0d1d';
        gameRoundedRect(ctx, door.x, door.y, door.w, door.h, size * 0.1);
        ctx.fill();
        // Heat rises from the bottom of the door.
        if (heat > 0) {
            ctx.fillStyle = heat === 1 ? '#ff9a4f' : '#c4683a';
            ctx.shadowColor = '#ff9a4f';
            ctx.shadowBlur = heat * 22;
            gameRoundedRect(ctx, door.x, door.y + door.h * (1 - heat), door.w, door.h * heat, size * 0.1);
            ctx.fill();
            ctx.shadowBlur = 0;
        }
        ctx.strokeStyle = '#98a8ff';
        ctx.lineWidth = 1.5;
        gameRoundedRect(ctx, door.x, door.y, door.w, door.h, size * 0.1);
        ctx.stroke();
        gameDrawBossEyes(ctx, door.x + door.w * 0.46, door.y + door.h * 0.42, door.w * 0.22, size * 0.15,
            heat > 0.6 ? '#4a0f14' : undefined);

        const panel = left + box.w * 0.84;
        ctx.fillStyle = '#92f0d0';
        ctx.font = `bold ${Math.round(size * 0.3)}px system-ui`;
        ctx.textAlign = 'center';
        ctx.fillText(boss.filling ? String(Math.ceil(boss.current.seconds - boss.energy)) : '0', panel, top + box.h * 0.32);
        [0.5, 0.66].forEach((y) => {
            ctx.fillStyle = '#aebdff';
            ctx.beginPath();
            ctx.arc(panel, top + box.h * y, size * 0.09, 0, Math.PI * 2);
            ctx.fill();
        });
        gameDrawBossLights(ctx, box);
    }

    function gameDrawRouter(ctx, box) {
        const size = game.player.size;
        const { charge } = game.boss;
        const top = -box.h / 2;

        // Antennas point at the high lane, and light up before a high wave.
        const highGlow = charge?.lane === 'high' ? charge.progress : 0;
        [0, 1, 2].forEach((index) => {
            const tip = gameAntennaTip(index);
            ctx.strokeStyle = '#7f90dc';
            ctx.lineWidth = Math.max(3, size * 0.09);
            ctx.lineCap = 'round';
            ctx.beginPath();
            ctx.moveTo((index - 1) * 0.36 * box.w, top + 4);
            ctx.lineTo(tip.x, tip.y);
            ctx.stroke();
            ctx.fillStyle = highGlow ? '#ffb27a' : '#aebdff';
            ctx.shadowColor = '#ffb27a';
            ctx.shadowBlur = highGlow * 22;
            ctx.beginPath();
            ctx.arc(tip.x, tip.y, size * (0.07 + highGlow * 0.09), 0, Math.PI * 2);
            ctx.fill();
            ctx.shadowBlur = 0;
        });

        gameDrawBossBody(ctx, box, size * 0.2);
        gameDrawBossEyes(ctx, -box.w * 0.06, top + box.h * 0.36, box.w * 0.19, size * 0.15);
        gameDrawBossLights(ctx, box);
    }

    // A drone carries the light in the course. In a fight, it leaves the eye of the boss.
    function gameDrawWatch(ctx, watch) {
        const source = game.boss ? gameEye() : gameDroneView(watch);
        const warning = watch.resolved ? 0 : gameWarning(watch);
        ctx.save();
        if (warning === 1) gameDrawSearchlight(ctx, source, (game.levelTime - watch.at) / GAME_WATCH_GRACE_SECONDS);
        if (!game.boss) gameDrawDrone(ctx, source, warning);
        ctx.restore();
    }

    // Drones enter from the right, search, and fly away.
    function gameDroneView(watch) {
        const { size } = game.player;
        const since = (start) => Math.max(0, (game.levelTime - start) / GAME_DRONE_SECONDS);
        const enter = Math.min(1, since(watch.at - GAME_LEAD_SECONDS));
        const leave = since(watch.at + watch.hold);
        const away = Math.max((1 - enter) ** 2, leave ** 2);
        // Keep the lens between the rows of orbs so a pickup never covers the warning.
        const y = Math.max((gameFlightY() + gameGroundY()) / 2, game.headroom + size * 0.75);
        return {
            x: game.width * 0.7 + away * (game.width * 0.3 + size),
            y: y + Math.sin(game.elapsed * 2.4) * size * 0.06,
            radius: size * 0.2
        };
    }

    // The light sweeps in while the watch cannot see yet. Its lower edge passes over a Spectre that has landed.
    function gameDrawSearchlight(ctx, { x, y, radius }, progress) {
        const { size } = game.player;
        const floor = gameLightFloor();
        const near = game.player.x + size;
        const end = -size * 2;
        const edge = (from, through) => from + (through.y - from) * (end - x) / (through.x - x);
        const top = y - radius * 0.5;
        const bottom = y + radius * 0.5;
        const reach = Math.hypot(x - end, game.height) * Math.min(1, progress);
        if (reach <= 0) return;
        const light = ctx.createRadialGradient(x, y, 0, x, y, x - end);
        light.addColorStop(0, 'rgba(255, 86, 94, .75)');
        light.addColorStop(1, 'rgba(255, 86, 94, .28)');
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, reach, 0, Math.PI * 2);
        ctx.clip();
        ctx.fillStyle = light;
        ctx.beginPath();
        ctx.moveTo(x, top);
        ctx.lineTo(end, edge(top, { x: near, y: gameFlightY() - size * 0.3 }));
        // The edge is lowest over the far side of the Spectre when it falls, and over the near side when it rises.
        ctx.lineTo(end, edge(bottom, { x: bottom < floor ? game.player.x : near, y: floor }));
        ctx.lineTo(x, bottom);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
    }

    // Tight source rectangles in arcade-items.webp keep the painted edges on the lane boundaries.
    const GAME_ITEM_SPRITES = Object.freeze({
        spikes: [26, 172, 388, 200],
        gate: [460, 84, 334, 300],
        aerial_spikes: [844, 154, 381, 201],
        drone: [22, 532, 392, 211],
        orb: [516, 512, 222, 222],
        terminal: [888, 470, 292, 312],
        clouds: [[20, 927, 387, 191], [435, 974, 387, 144], [844, 926, 390, 192]]
    });

    function gameDrawItem(ctx, sprite, x, y, width, height) {
        ctx.drawImage(gameItemImage, ...sprite, x, y, width, height);
    }

    function gameDrawDrone(ctx, { x, y }, warning) {
        const size = game.player.size;
        if (gameImageReady(gameItemImage)) {
            // Center the lens on the origin of the searchlight.
            gameDrawItem(ctx, GAME_ITEM_SPRITES.drone, x - size * 0.86, y - size * 0.38, size * 1.72, size * 0.93);
            if (warning > 0) {
                const radius = size * (0.15 + 0.04 * warning);
                ctx.fillStyle = '#ff344e';
                ctx.shadowColor = '#ff2036';
                ctx.shadowBlur = 6 + 12 * warning;
                ctx.beginPath();
                ctx.arc(x, y, radius, 0, Math.PI * 2);
                ctx.fill();
                ctx.fillStyle = '#fff1cb';
                ctx.fillRect(x - radius * 0.4, y - radius * 0.4, radius * 0.65, radius * 0.65);
            }
            return;
        }
        ctx.strokeStyle = '#98a8ff';
        ctx.lineWidth = 2;
        [-1, 1].forEach((side) => {
            const rotor = x + side * size * 0.52;
            ctx.beginPath();
            ctx.moveTo(x, y - size * 0.1);
            ctx.lineTo(rotor, y - size * 0.3);
            ctx.moveTo(rotor - size * 0.24, y - size * 0.34);
            ctx.lineTo(rotor + size * 0.24, y - size * 0.34);
            ctx.stroke();
        });
        ctx.fillStyle = '#2b3568';
        gameRoundedRect(ctx, x - size * 0.42, y - size * 0.22, size * 0.84, size * 0.46, size * 0.2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = warning ? '#ff565e' : '#5ce7e4';
        ctx.shadowColor = ctx.fillStyle;
        ctx.shadowBlur = 14;
        ctx.beginPath();
        ctx.arc(x - size * 0.16, y + size * 0.02, size * (0.14 + 0.08 * warning), 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
    }

    // Slow waves instead of flashes, which could harm people with photosensitive epilepsy.
    function gameDrawCurrent(ctx, points, color, width) {
        ctx.save();
        ctx.lineCap = 'square';
        ctx.lineJoin = 'miter';
        ctx.beginPath();
        ctx.moveTo(Math.round(points[0][0]), Math.round(points[0][1]));
        // Follow the same wave with short steps, including the diagonal from the emitter.
        for (let i = 1; i < points.length; i += 1) {
            const [x, y] = points[i - 1];
            const dx = points[i][0] - x;
            const dy = points[i][1] - y;
            const steps = Math.max(1, Math.ceil(Math.abs(dy) / 4));
            for (let step = 0; step < steps; step += 1) {
                const mid = Math.round(x + dx * (step + 0.5) / steps);
                ctx.lineTo(mid, Math.round(y + dy * step / steps));
                ctx.lineTo(mid, Math.round(y + dy * (step + 1) / steps));
            }
        }
        const [endX, endY] = points.at(-1);
        ctx.lineTo(Math.round(endX), Math.round(endY));
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.round(width);
        ctx.shadowColor = color;
        ctx.shadowBlur = 8;
        ctx.stroke();
        ctx.shadowBlur = 0;
        ctx.strokeStyle = '#fff3e4';
        ctx.lineWidth = Math.max(1, Math.round(width * 0.32));
        ctx.stroke();
        ctx.restore();
    }

    function gameCurrentPoints(from, to, y, height) {
        const step = game.player.size * 0.26;
        const count = Math.max(2, Math.ceil(Math.abs(to - from) / step));
        return Array.from({ length: count + 1 }, (_, index) => [
            from + (to - from) * index / count,
            y + Math.sin(index * 2.3 + game.elapsed * 6) * height * (index % 2 ? 1 : -1)
        ]);
    }

    function gameDrawCloudBank(ctx, zone) {
        // Overlap neighboring puffs, keeping both outer edges at the ends of the hazard.
        const clouds = GAME_ITEM_SPRITES.clouds;
        const count = Math.max(1, Math.round(zone.w / (zone.h * 1.8)));
        const overlap = count > 1 ? zone.h * 0.42 : 0;
        const step = (zone.w - overlap) / count;
        const width = step + overlap;
        const bottom = zone.y + zone.h * 0.92;
        for (let i = 0; i < count; i++) {
            const x = zone.x + i * step;
            if (x + width < 0 || x > game.width) continue;
            const sprite = clouds[i % clouds.length];
            const height = zone.h * sprite[3] / 210;
            gameDrawItem(ctx, sprite, x, bottom - height, width, height);
        }
    }

    // A live floor or a storm cloud, as long as the time it takes to pass.
    function gameDrawZone(ctx, zone) {
        const size = game.player.size;
        const low = zone.lane === 'low';
        const from = Math.max(-size, zone.x);
        const to = Math.min(game.width + size, zone.x + zone.w);
        if (to <= from) return;
        ctx.save();
        if (low) {
            const glow = ctx.createLinearGradient(0, zone.y - size * 0.3, 0, zone.y + zone.h);
            glow.addColorStop(0, 'rgba(255, 118, 124, 0)');
            glow.addColorStop(1, 'rgba(255, 118, 124, .5)');
            ctx.fillStyle = glow;
            ctx.fillRect(from, zone.y - size * 0.3, to - from, zone.h + size * 0.3);
            const points = gameCurrentPoints(from, to, zone.y + zone.h * 0.45, zone.h * 0.28);
            if (gameImageReady(gameItemImage)) {
                const width = Math.min(zone.h * 0.94, zone.w * 0.5);
                const right = zone.x + zone.w - width;
                const terminal = GAME_ITEM_SPRITES.terminal;
                gameDrawItem(ctx, terminal, zone.x, zone.y, width, zone.h);
                gameDrawItem(ctx, terminal, right, zone.y, width, zone.h);
                const tip = zone.y + zone.h * 0.15;
                if (from === zone.x) points[0] = [zone.x + width / 2, tip];
                if (to === zone.x + zone.w) points[points.length - 1] = [right + width / 2, tip];
                gameDrawCurrent(ctx, points, '#ff767c', size * 0.09);
            } else {
                gameDrawCurrent(ctx, points, '#ff767c', size * 0.09);
                [zone.x, zone.x + zone.w].forEach((x) => {
                    ctx.fillStyle = '#4a5899';
                    gameRoundedRect(ctx, x - size * 0.1, zone.y - size * 0.12, size * 0.2, zone.h + size * 0.12, 3);
                    ctx.fill();
                    ctx.fillStyle = '#ff767c';
                    ctx.beginPath();
                    ctx.arc(x, zone.y - size * 0.12, size * 0.1, 0, Math.PI * 2);
                    ctx.fill();
                });
            }
        } else if (gameImageReady(gameItemImage)) {
            gameDrawCloudBank(ctx, zone);
            const points = gameCurrentPoints(from, to, zone.y + zone.h * 0.92, zone.h * 0.08);
            gameDrawCurrent(ctx, points, '#ffb27a', size * 0.06);
        } else {
            const bottom = zone.y + zone.h * 0.62;
            const puff = size * 0.62;
            const count = Math.max(1, Math.round(zone.w / (puff * 1.1)));
            ctx.fillStyle = '#2d2a52';
            ctx.shadowColor = 'rgba(255, 178, 122, .6)';
            ctx.shadowBlur = 14;
            // One path, so the puffs join into a single cloud.
            ctx.beginPath();
            for (let i = 0; i <= count; i += 1) {
                const x = zone.x + zone.w * i / count;
                const radius = puff * (0.8 + 0.2 * Math.sin(i * 1.7));
                if (x < -puff || x > game.width + puff) continue;
                ctx.moveTo(x + radius, bottom - puff * 0.75);
                ctx.arc(x, bottom - puff * 0.75, radius, 0, Math.PI * 2);
            }
            ctx.fill();
            ctx.shadowBlur = 0;
            gameDrawCurrent(ctx, gameCurrentPoints(from, to, bottom + zone.h * 0.1, zone.h * 0.16), '#ffb27a', size * 0.08);
        }
        ctx.restore();
    }

    // A beam leaves the door for the high lane, and the base for the floor.
    function gameBeamPoints(beam) {
        const box = gameBossBox();
        const size = game.player.size;
        const y = beam.lane === 'high' ? beam.y + beam.h / 2 : beam.y + beam.h * 0.4;
        const origin = box.art ? gameBossPort(box, beam.lane) : beam.lane === 'high'
            ? { x: box.x + box.w * 0.38, y: box.y + box.h * 0.42 }
            : { x: box.x + box.w * 0.15, y: box.y + box.h * 0.88 };
        const points = [[origin.x, origin.y]];
        const edge = box.x - size * 0.2;
        // In portrait mode the high lane can be well above the boss. Clear its health bar first.
        if (beam.lane === 'high' && y < box.y + size * 0.25) {
            points.push([edge, box.y + size * 0.25]);
        }
        return points.concat(gameCurrentPoints(edge, -size * 0.3, y, size * 0.09));
    }

    function gameDrawBeam(ctx, beam) {
        const warning = gameWarning(beam);
        if (warning === 0 || beam !== gameNextBeam()) return;
        const size = game.player.size;
        ctx.save();
        ctx.globalAlpha = warning === 1 ? 1 : 0.15 + warning * 0.3;
        gameDrawCurrent(
            ctx, gameBeamPoints(beam), beam.lane === 'high' ? '#ffb27a' : '#ff767c',
            size * (warning === 1 ? 0.32 : 0.05)
        );
        ctx.restore();
    }

    function gameDrawProgress(ctx) {
        // The label on the left needs 72 pixels.
        const width = Math.min(320, game.width * 0.5, game.width - 144);
        if (width <= 0) return;
        const x = (game.width - width) / 2;
        const y = game.height - 11;
        ctx.save();
        ctx.fillStyle = 'rgba(180, 194, 255, .18)';
        gameRoundedRect(ctx, x, y, width, 5, 2.5);
        ctx.fill();
        ctx.fillStyle = GAME_SCENERY[gameLevel().theme].edge;
        gameRoundedRect(ctx, x, y, width * Math.min(1, game.levelTime / gameLevel().bossAt), 5, 2.5);
        ctx.fill();
        ctx.fillStyle = 'rgba(226, 231, 255, .8)';
        ctx.font = 'bold 9px system-ui';
        ctx.textAlign = 'right';
        ctx.fillText('LEVEL ' + game.level, x - 8, y + 6);
        ctx.restore();
    }

    function gameSensingActive() {
        return conn.movement >= gameThreshold();
    }

    function gameSensorTimedOut(now) {
        // Allow a missed reading even when the sensor evaluates less often.
        return now - game.lastTelemetryAt > Math.max(GAME_MIN_SENSOR_TIMEOUT_MS, 2 * motionIntervalMs());
    }

    function gameOnTelemetry() {
        if (route !== 'tool-game' || !$('.game-screen')) return;
        if (!hasLiveDetection()) {
            gamePause();
            return;
        }
        const now = performance.now();
        // A late sample can beat the next animation frame to the timeout.
        const timedOut = gameSensorTimedOut(now);
        if (conn.mode === 'direct' && timedOut && (game.phase === 'running' || game.phase === 'ready')) gamePause();
        game.waitingForReading = false;
        if (game.steadySince === null || timedOut) {
            game.steadySince = now;
            if (gameBeforeCountdown() && !gameAudio.track?.source) void gameStartMusic();
        }
        game.lastTelemetryAt = now;
        gameSetFlight(gameSensingActive());
        // The course stays frozen until readings are steady, so a pause never needs protection.
        if (game.phase === 'paused' && game.steadySince !== null
                && now - game.steadySince >= GAME_SENSOR_RECOVERY_MS) gameResume();
        // Demo and sensor records differ, and the connection can change while the game is idle.
        if (game.phase === 'idle' && game.shownRecord !== gameRecordKey()) gameUpdateStats();
        gameStartPreview();
    }

    function gameRoundedRect(ctx, x, y, width, height, radius) {
        const r = Math.min(radius, width / 2, height / 2);
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.arcTo(x + width, y, x + width, y + height, r);
        ctx.arcTo(x + width, y + height, x, y + height, r);
        ctx.arcTo(x, y + height, x, y, r);
        ctx.arcTo(x, y, x + width, y, r);
        ctx.closePath();
    }

    // Cover the sky without stretching the panorama. Keep its focal point near
    // the upper third, and limit sideways drift on tall phone screens.
    function gameDrawBackdrop(ctx, ground, courseTime) {
        const image = gameBackdrops.get(gameLevel().theme)?.image;
        if (!gameImageReady(image)) {
            const sky = ctx.createLinearGradient(0, 0, 0, ground);
            sky.addColorStop(0, '#070810');
            sky.addColorStop(1, GAME_SCENERY[gameLevel().theme].metal);
            ctx.fillStyle = sky;
            ctx.fillRect(0, 0, game.width, ground);
            return;
        }
        const ratio = game.width / ground;
        const width = Math.min(image.naturalWidth, image.naturalHeight * ratio);
        const height = Math.min(image.naturalHeight, image.naturalWidth / ratio);
        const margin = image.naturalWidth - width;
        const drift = Math.min(margin * 0.36, width * 0.4) * Math.sin(courseTime * 0.06);
        const x = margin * 0.44 + drift;
        const y = (image.naturalHeight - height) * 0.38;
        ctx.save();
        ctx.imageSmoothingEnabled = width > game.width * game.dpr;
        ctx.drawImage(image, x, y, width, height, 0, 0, game.width, ground);
        // Give gold pickups and incoming waves contrast against windows and bright skies.
        const shade = ctx.createLinearGradient(0, 0, 0, ground);
        shade.addColorStop(0.18, 'rgba(7, 8, 24, 0)');
        shade.addColorStop(0.47, 'rgba(7, 8, 24, .26)');
        shade.addColorStop(0.8, 'rgba(7, 8, 24, 0)');
        ctx.fillStyle = shade;
        ctx.fillRect(0, 0, game.width, ground);
        ctx.restore();
    }

    const GAME_SCENERY = Object.freeze({
        factory: { edge: '#ffcb81', trim: '#ce6c38', metal: '#693941', shadow: '#301f2a' },
        patrol:  { edge: '#9bffe9', trim: '#36bdbb', metal: '#205069', shadow: '#102432' },
        storm:   { edge: '#e7dcff', trim: '#ac83ff', metal: '#504287', shadow: '#211d43' },
        glitch:  { edge: '#ffadda', trim: '#fb49b8', metal: '#933272', shadow: '#2c1134' }
    });

    // Small, slow details at different depths keep the lanes clear for hazards.
    function gameDrawWeather(ctx, theme, width, ground, scroll, courseTime) {
        const { elapsed } = game;
        const span = width + 60;
        const spacing = { factory: 32, patrol: 100, storm: 14, glitch: 68 }[theme];
        const count = Math.ceil(span / spacing);
        ctx.save();
        for (let i = 0; i < count; i++) {
            const depth = 1 + i % 3;
            const phase = i * 0.618;
            const speed = theme === 'patrol' ? 14 : 3;
            const travel = (scroll * 0.06 + courseTime * speed) * depth;
            const offset = (i * span / count - travel) % span;
            const x = Math.round(offset < 0 ? offset + span : offset) - 30;
            if (theme === 'factory') {
                // Heat carries embers up from the foundry.
                const rise = (phase + elapsed * 0.036 * depth) % 1;
                ctx.globalAlpha = 0.74 * (1 - rise);
                ctx.fillStyle = i % 3 ? '#ff8b4e' : '#ffe59f';
                ctx.fillRect(x + Math.round(3 * Math.sin(elapsed + i)), Math.round(ground * (1 - rise)), 1, depth);
            } else if (theme === 'patrol') {
                // Distant traffic leaves a thin light trail between towers.
                const y = Math.round(ground * (0.18 + (phase % 1) * 0.54));
                ctx.fillStyle = '#6deeda';
                ctx.globalAlpha = 0.18;
                ctx.fillRect(x, y, depth * 6, 1);
                ctx.globalAlpha = 0.72;
                ctx.fillRect(x, y, 3, 1);
            } else if (theme === 'storm') {
                const drop = (phase + elapsed * 0.48 * depth) % 1;
                const y = Math.round(drop * ground);
                const left = x - Math.round(drop * 19);
                ctx.fillStyle = '#d7daff';
                ctx.globalAlpha = 0.08 * depth;
                ctx.fillRect(left, y, 1, depth);
                ctx.fillRect(left - 1, y + depth, 1, depth);
            } else {
                const y = Math.round(((phase + elapsed * 0.02) % 1) * ground);
                ctx.globalAlpha = 0.14 + 0.1 * Math.sin(elapsed * 3 + i);
                ctx.fillStyle = i % 2 ? '#ff43cb' : '#59f2ff';
                ctx.fillRect(x, y, depth * 7, 1);
                ctx.fillRect(x + 4, y + 2, depth * 3, 1);
            }
        }
        ctx.restore();
    }

    function gameDrawGrid(ctx, width, height, scroll) {
        // Project the grid away from the viewer, with the vanishing point in the center.
        ctx.strokeStyle = '#b33180';
        ctx.lineWidth = 0.7;
        ctx.beginPath();
        for (let x = -(scroll % 28); x < width + 28; x += 28) {
            ctx.moveTo(x, 2);
            ctx.lineTo(x + (x - width / 2) * 0.7, height);
        }
        for (let y = 4; y < height; y = Math.round(y * 1.65)) {
            ctx.moveTo(0, y);
            ctx.lineTo(width, y);
        }
        ctx.stroke();
    }

    function gameDrawPlatform(ctx, theme, width, height, scroll) {
        const { edge, trim, metal, shadow } = GAME_SCENERY[theme];
        const floor = ctx.createLinearGradient(0, 0, 0, height);
        floor.addColorStop(0, shadow);
        floor.addColorStop(1, '#080913');
        ctx.fillStyle = floor;
        ctx.fillRect(0, 0, width, height);
        ctx.fillStyle = edge;
        ctx.fillRect(0, 0, width, 1);
        ctx.fillStyle = trim;
        ctx.fillRect(0, 1, width, 1);
        if (theme === 'glitch') {
            gameDrawGrid(ctx, width, height, scroll);
            return;
        }

        for (let x = -(scroll % 64); x < width; x += 64) {
            if (theme === 'factory') {
                // Riveted conveyor plates with diagonal copper stripes.
                ctx.fillStyle = metal;
                ctx.fillRect(x + 1, 3, 62, 10);
                ctx.fillStyle = shadow;
                ctx.fillRect(x + 11, 5, 42, 6);
                ctx.fillStyle = trim;
                for (let i = 0; i < 5; i++) {
                    ctx.fillRect(x + 16 + i * 7, 6, 4, 2);
                    ctx.fillRect(x + 14 + i * 7, 8, 4, 2);
                }
                ctx.fillStyle = edge;
                ctx.fillRect(x + 5, 7, 2, 2);
                ctx.fillRect(x + 57, 7, 2, 2);
            } else if (theme === 'patrol') {
                // An elevated rail with inset lights and paired supports.
                ctx.fillStyle = metal;
                ctx.fillRect(x, 3, 64, 3);
                ctx.fillRect(x, 10, 64, 1);
                ctx.fillRect(x + 4, 6, 4, 10);
                ctx.fillRect(x + 9, 6, 2, 10);
                ctx.fillStyle = trim;
                ctx.fillRect(x + 14, 7, 47, 1);
                ctx.fillStyle = edge;
                ctx.fillRect(x + 16, 4, 12, 1);
                ctx.fillRect(x + 30, 4, 2, 1);
            } else {
                // A stepped conduit runs between the relay contacts.
                ctx.fillStyle = metal;
                ctx.fillRect(x, 4, 64, 9);
                ctx.fillStyle = shadow;
                ctx.fillRect(x, 5, 64, 7);
                ctx.fillStyle = trim;
                ctx.fillRect(x, 6, 18, 1);
                ctx.fillRect(x + 18, 7, 2, 2);
                ctx.fillRect(x + 20, 9, 24, 1);
                ctx.fillRect(x + 44, 7, 2, 2);
                ctx.fillRect(x + 46, 6, 18, 1);
                ctx.fillStyle = edge;
                ctx.fillRect(x + 30, 8, 4, 3);
            }
        }
    }

    function gameDrawBackground(ctx) {
        const { theme, bossAt } = gameLevel();
        // The camera stops at the arena. Combat and local effects keep their own clocks.
        const courseTime = Math.min(game.levelTime, bossAt);
        const ground = Math.round(gameGroundY());
        gameDrawBackdrop(ctx, ground, courseTime);
        // Keep the decorative pixels aligned to the canvas at any zoom.
        const unit = Math.max(1, Math.round(Math.min(game.height / 220, game.width / 180)));
        const width = game.width / unit;
        const scroll = Math.round(gameLevelSpeed() * courseTime / unit);
        ctx.save();
        ctx.scale(unit, unit);
        gameDrawWeather(ctx, theme, width, ground / unit, scroll, courseTime);
        ctx.translate(0, ground / unit);
        gameDrawPlatform(ctx, theme, width, (game.height - ground) / unit, scroll);
        ctx.restore();
    }

    function gameDrawOrb(ctx, entity) {
        const y = entity.y + Math.sin(entity.phase) * 2.2;
        ctx.save();
        ctx.shadowColor = 'rgba(255, 194, 91, .82)';
        ctx.shadowBlur = 13;
        if (gameImageReady(gameItemImage)) {
            const { x, radius } = entity;
            gameDrawItem(ctx, GAME_ITEM_SPRITES.orb, x - radius, y - radius, radius * 2, radius * 2);
            ctx.restore();
            return;
        }
        const glow = ctx.createRadialGradient(
            entity.x - entity.radius * 0.35,
            y - entity.radius * 0.4,
            entity.radius * 0.1,
            entity.x,
            y,
            entity.radius
        );
        glow.addColorStop(0, '#fff5c0');
        glow.addColorStop(0.34, '#f8c86d');
        glow.addColorStop(1, '#bd7138');
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(entity.x, y, entity.radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }

    function gameDrawChip(ctx, x, y, width, height, { hanging = false, label = '' } = {}) {
        const pinLength = Math.max(3, Math.min(7, width * 0.16));
        const pinCount = Math.max(2, Math.floor(height / Math.max(7, height * 0.2)));
        ctx.save();
        ctx.shadowColor = 'rgba(76, 123, 238, .52)';
        ctx.shadowBlur = 10;
        const body = ctx.createLinearGradient(x, y, x + width, y + height);
        body.addColorStop(0, '#5868a8');
        body.addColorStop(0.35, '#222a55');
        body.addColorStop(1, '#11162e');
        ctx.fillStyle = body;
        gameRoundedRect(ctx, x, y, width, height, Math.min(6, width * 0.16));
        ctx.fill();
        ctx.strokeStyle = '#98a8ff';
        ctx.globalAlpha = 0.72;
        ctx.lineWidth = 1;
        gameRoundedRect(ctx, x + 1, y + 1, width - 2, height - 2, Math.min(5, width * 0.13));
        ctx.stroke();
        ctx.globalAlpha = 1;

        ctx.fillStyle = '#090d20';
        gameRoundedRect(ctx, x + width * 0.22, y + height * 0.2, width * 0.56, height * 0.58, 3);
        ctx.fill();
        ctx.strokeStyle = 'rgba(92, 231, 228, .7)';
        ctx.lineWidth = 1;
        for (let i = 0; i < 3; i += 1) {
            const traceY = y + height * (0.34 + i * 0.15);
            ctx.beginPath();
            ctx.moveTo(x + width * 0.08, traceY);
            ctx.lineTo(x + width * 0.22, traceY);
            ctx.lineTo(x + width * 0.28, traceY + (i - 1) * 2);
            ctx.stroke();
        }
        if (label) {
            ctx.fillStyle = '#c2ccff';
            ctx.globalAlpha = 0.78;
            ctx.font = `bold ${Math.max(5, Math.min(8, width * 0.2))}px system-ui`;
            ctx.textAlign = 'center';
            ctx.fillText(label, x + width * 0.5, y + height * 0.62);
            ctx.globalAlpha = 1;
        }
        ctx.fillStyle = '#b8c8ff';
        for (let i = 0; i < pinCount; i += 1) {
            const pinY = y + height * ((i + 0.5) / pinCount) - 1;
            ctx.fillRect(x - pinLength, pinY, pinLength, 2);
            ctx.fillRect(x + width, pinY, pinLength, 2);
        }
        if (hanging) {
            ctx.fillStyle = '#c1ccff';
            const bottomPins = Math.max(2, Math.floor(width / 9));
            for (let i = 0; i < bottomPins; i += 1) {
                const pinX = x + width * ((i + 0.5) / bottomPins) - 1;
                ctx.fillRect(pinX, y + height, 2, pinLength);
            }
        }
        ctx.restore();
    }

    function gameDrawObstacle(ctx, entity) {
        if (gameImageReady(gameItemImage)) {
            ctx.save();
            ctx.shadowColor = GAME_SCENERY[gameLevel().theme].edge;
            ctx.shadowBlur = 5;
            gameDrawItem(ctx, GAME_ITEM_SPRITES[entity.obstacleKind], entity.x, entity.y, entity.w, entity.h);
            ctx.restore();
            return;
        }
        if (entity.obstacleKind === 'aerial_spikes') {
            gameDrawChip(ctx, entity.x, entity.y + entity.h * 0.16, entity.w, entity.h * 0.74, {
                hanging: true,
                label: 'IO',
            });
            return;
        }

        if (entity.obstacleKind === 'gate') {
            gameDrawChip(ctx, entity.x, entity.y, entity.w, entity.h, { label: 'ESP' });
            return;
        }

        gameDrawChip(ctx, entity.x, entity.y, entity.w, entity.h, { label: 'IC' });
    }

    // The Spectre leans back to catch an attack, and forward to throw it.
    function gameForceLean() {
        const strike = game.phase === 'running' && game.strikes.at(-1);
        if (!strike) return 0;
        const age = game.levelTime - strike.at;
        return age < GAME_GRAB_SECONDS
            ? -0.22 * Math.sin(age / GAME_GRAB_SECONDS * Math.PI / 2)
            : 0.3 * Math.sin((age - GAME_GRAB_SECONDS) / GAME_THROW_SECONDS * Math.PI);
    }

    function gameDrawPlayer(ctx) {
        const player = game.player;
        const { edge, trim } = GAME_SCENERY[gameLevel().theme];
        const pixel = Math.max(2, Math.round(player.size / 18));
        const center = Math.round(player.x + player.size / 2);
        const canFloat = game.phase === 'idle' || game.phase === 'intro' || game.phase === 'ready' || game.phase === 'running';
        const bobAmplitude = game.flightActive ? 2.6 : (player.grounded ? 1.2 : 1.8);
        const bob = canFloat
            ? Math.sin(game.elapsed * (game.flightActive ? 7.5 : 10)) * bobAmplitude
            : 0;
        const fallen = game.phase === 'done' && !game.won;
        const sinceHit = game.safeTime > 0 ? GAME_SAFE_SECONDS - game.safeTime : Infinity;
        const recoil = Math.max(0, 1 - sinceHit / GAME_RECOIL_SECONDS) ** 2;
        const rotation = fallen
            ? -0.34
            : Math.max(-0.18, Math.min(0.18, player.vy / (game.height * 4))) - recoil * 0.5 + gameForceLean();
        ctx.save();
        ctx.globalAlpha = 0.38;
        ctx.fillStyle = '#05060b';
        const ground = Math.round(gameGroundY());
        const half = Math.round(player.size * (player.grounded ? 0.42 : 0.3));
        ctx.fillRect(center - half, ground + pixel, 2 * half, pixel);
        ctx.fillRect(center - half + 2 * pixel, ground + 2 * pixel, 2 * half - 4 * pixel, pixel);

        if (game.phase === 'running' && game.stage === 'course') {
            // Bend the trail away from the climb or descent, keeping the lane ahead clear.
            const drift = Math.max(-0.25, Math.min(0.25, player.vy / game.height * 0.12));
            const tail = player.y + bob + player.size * 0.65;
            for (let i = 0; i < 9; i += 1) {
                const age = (game.elapsed * 1.25 + i / 9) % 1;
                const x = player.x + player.size * (0.25 - age);
                const y = tail + (i % 3 - 1) * pixel * 2 - age * drift * player.size;
                ctx.fillStyle = i % 3 ? edge : trim;
                ctx.globalAlpha = (1 - age) * (game.flightActive ? 0.95 : 0.56);
                ctx.fillRect(Math.round(x), Math.round(y), (3 - Math.floor(age * 3)) * pixel, pixel);
            }
        }
        ctx.restore();

        // A hit throws the Spectre back in a red glow. It then fades in and out while it is protected,
        // slowly enough to stay below the flash rate that can harm people with photosensitive epilepsy.
        const hurt = recoil > 0;
        ctx.save();
        ctx.translate(player.x + player.size * (0.5 - recoil * 0.45), player.y + player.size / 2 + bob);
        if (hurt) {
            const glow = ctx.createRadialGradient(0, 0, player.size * 0.2, 0, 0, player.size * 1.1);
            glow.addColorStop(0, `rgba(255, 70, 80, ${0.85 * recoil})`);
            glow.addColorStop(1, 'rgba(255, 70, 80, 0)');
            ctx.fillStyle = glow;
            ctx.beginPath();
            ctx.arc(0, 0, player.size * 1.1, 0, Math.PI * 2);
            ctx.fill();
        }
        ctx.rotate(rotation);
        ctx.scale(1 + recoil * 0.18, 1 - recoil * 0.22);
        ctx.shadowColor = fallen || hurt ? 'rgba(255, 103, 109, .9)' : trim;
        ctx.shadowBlur = fallen || hurt ? 20 : 8;
        if (game.safeTime > 0 && !fallen) ctx.globalAlpha = 0.6 + 0.3 * Math.cos(sinceHit * Math.PI * 4);
        if (gameImageReady(gameGhostImage)) {
            ctx.drawImage(gameGhostImage, -player.size / 2, -player.size / 2, player.size, player.size);
        } else {
            ctx.fillStyle = '#4b7bee';
            gameRoundedRect(ctx, -player.size / 2, -player.size / 2, player.size, player.size, player.size * 0.42);
            ctx.fill();
        }
        ctx.restore();
        if (sinceHit < GAME_HEART_SECONDS) {
            const step = sinceHit / GAME_HEART_SECONDS;
            gameDrawHeart(ctx, player.x + player.size / 2, player.y - player.size * (0.25 + 0.5 * Math.min(1, step * 2.5)),
                player.size, Math.max(0, step - 0.2) / 0.8);
        }
    }

    // The same heart breaks on damage and comes back when the pair reunites.
    function gameDrawHeart(ctx, x, y, size, apart = 0) {
        const pixel = Math.max(1, Math.round(size / 18));
        const colors = { '#': '#521633', '+': '#ffbdc3', r: '#ff5a64', d: '#b82853' };
        const heart = [
            '  ###   ###  ',
            ' #+rr# #rrr# ',
            '#++rrr#rrrrr#',
            '#+rrrrrrrrrd#',
            '#rrrrrrrrrrd#',
            ' #rrrrrrrrd# ',
            '  #rrrrrrd#  ',
            '   #rrrrd#   ',
            '    #rrd#    ',
            '     #d#     ',
            '      #      '
        ];
        ctx.save();
        ctx.translate(x, y);
        ctx.globalAlpha = 1 - apart ** 2;
        [-1, 1].forEach((side) => {
            ctx.save();
            ctx.translate(side * size * 0.25 * apart, apart ** 2 * size * 0.35);
            ctx.rotate(side * apart * 0.6);
            ctx.scale(pixel, pixel);
            heart.forEach((row, line) => {
                // Offset the crack a pixel at a time down the center.
                const split = 6 + [0, 1, 0, -1][line % 4];
                const start = side < 0 ? 0 : split;
                const end = side < 0 ? split : row.length;
                for (let column = start; column < end; column += 1) {
                    if (row[column] === ' ') continue;
                    ctx.fillStyle = colors[row[column]];
                    ctx.fillRect(column - 6.5, line - 5, 1, 1);
                }
            });
            ctx.restore();
        });
        ctx.restore();
    }

    /* ------------------------------------------------------- rescue story */

    function gameSceneStep(time, start, end) {
        const t = Math.max(0, Math.min(1, (time - start) / (end - start)));
        return t * t * (3 - 2 * t);
    }

    function gameDrawStorySpectre(ctx, image, x, y, size) {
        const pink = image === gamePinkImage;
        ctx.save();
        ctx.translate(x, y);
        ctx.shadowColor = pink ? '#ff59bc' : '#497bff';
        ctx.shadowBlur = 12;
        if (gameImageReady(image)) {
            ctx.drawImage(image, -size / 2, -size / 2, size, size);
        } else {
            ctx.scale(size / 20, size / 20);
            ctx.fillStyle = pink ? '#ec288c' : '#2954ec';
            gameRoundedRect(ctx, -8, -9, 16, 17, 7);
            ctx.fill();
            ctx.fillRect(-8, 2, 16, 5);
            for (const dx of [-8, -2, 4]) ctx.fillRect(dx, 6, 4, 3);
            ctx.fillStyle = '#fff';
            for (const dx of [-4, 2]) ctx.fillRect(dx, -4, 2, 4);
            for (const radius of [1, 4]) {
                ctx.beginPath();
                ctx.arc(0, 6, radius, Math.PI * 1.2, Math.PI * 1.8);
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 1.4;
                ctx.stroke();
            }
        }
        ctx.restore();
    }

    // Both halves of the cage slide apart. The lock drops as the light bars retract.
    function gameDrawCage(ctx, x, y, width, open) {
        ctx.save();
        ctx.translate(x, y);
        ctx.scale(width / 40, width / 40);
        ctx.fillStyle = `rgba(12, 6, 37, ${0.86 * (1 - open)})`;
        ctx.fillRect(-18, -21, 36, 41);
        gameDrawStorySpectre(ctx, gamePinkImage, 0, -1, 40 * GAME_CAGE_GHOST_SCALE);
        ctx.globalAlpha = 1 - open ** 2;
        for (const side of [-1, 1]) {
            ctx.save();
            ctx.scale(side, 1);
            ctx.translate(open * 18, 0);
            ctx.fillStyle = '#100a28';
            ctx.fillRect(15, -21, 5, 42);
            ctx.fillStyle = '#7162ae';
            ctx.fillRect(16, -18, 3, 36);
            ctx.fillStyle = '#cac2ff';
            ctx.fillRect(16, -18, 1, 36);
            ctx.shadowColor = '#46ecff';
            ctx.shadowBlur = 5;
            ctx.fillStyle = 'rgba(125, 245, 255, .8)';
            ctx.fillRect(8, -18, 1, 36 * (1 - open));
            ctx.shadowBlur = 0;
            for (const end of [-1, 1]) {
                ctx.save();
                ctx.scale(1, end);
                ctx.fillStyle = '#0a061f';
                ctx.fillRect(0, 16, 20, 7);
                ctx.fillRect(0, 22, 16, 3);
                ctx.fillStyle = '#635592';
                ctx.fillRect(0, 17, 19, 4);
                ctx.fillStyle = '#c9caff';
                ctx.fillRect(0, 17, 16, 1);
                ctx.fillStyle = '#3cf4ff';
                ctx.fillRect(1, 19, 10, 1);
                ctx.fillRect(15, 18, 2, 2);
                ctx.restore();
            }
            ctx.restore();
        }
        ctx.translate(0, 15 + open * 17);
        ctx.rotate(open * 0.6);
        ctx.fillStyle = '#180b2d';
        ctx.fillRect(-6, -1, 12, 10);
        ctx.fillRect(-4, -5, 8, 5);
        ctx.fillStyle = '#ffe4ad';
        ctx.fillRect(-3, -4, 6, 4);
        ctx.fillStyle = '#382157';
        ctx.fillRect(-1, -3, 2, 3);
        ctx.fillStyle = '#ffae32';
        ctx.fillRect(-5, 0, 10, 7);
        ctx.fillStyle = '#fff299';
        ctx.fillRect(-5, 0, 10, 1);
        ctx.fillStyle = '#371136';
        ctx.fillRect(-1, 2, 2, 3);
        ctx.restore();
    }

    // Use the final boss's own tile in the opening, before a combat phase exists.
    function gameDrawCaptor(ctx, x, y, size) {
        ctx.save();
        ctx.translate(x, y);
        ctx.shadowColor = '#e535dd';
        ctx.shadowBlur = 14;
        if (gameImageReady(gameBossImage)) {
            const tile = gameBossImage.naturalWidth / 2;
            ctx.drawImage(gameBossImage, tile, tile, tile, tile, -size / 2, -size / 2, size, size);
        } else {
            ctx.scale(size / 32, size / 32);
            ctx.fillStyle = '#1a0a32';
            ctx.fillRect(-13, -9, 26, 19);
            ctx.fillRect(-12, -14, 4, 8);
            ctx.fillRect(8, -14, 4, 8);
            gameDrawBossEyes(ctx, 0, -2, 5, 3.8, '#ff45bf');
            ctx.fillStyle = '#ff45bf';
            for (let i = -6; i <= 6; i += 3) ctx.fillRect(i, 3 + Math.abs(i % 6), 3, 2);
        }
        ctx.restore();
    }

    function gameRoseSize() {
        return game.player.size * 0.94;
    }

    // The opening and the reunion share the same positions on the playing field.
    function gameRoseX() {
        const { x, size } = game.player;
        return x + size / 2 + size * 1.12;
    }

    function gameDrawSharedHeart(ctx, apart = 0) {
        const { x, y, size } = game.player;
        const centerY = Math.max(y - size * 0.25, game.headroom + size * 0.24);
        gameDrawHeart(ctx, (x + size / 2 + gameRoseX()) / 2, centerY, size * 0.56, apart);
    }

    function gameDrawOpening(ctx) {
        const { player, width, height } = game;
        const { size } = player;
        const idle = game.phase === 'idle';
        const t = idle ? 0 : game.reducedMotion ? 2.8 : game.elapsed;
        const roseX = gameRoseX();
        const roseY = player.y + size / 2 + Math.sin(game.elapsed * 4) * 1.5;
        const roseSize = gameRoseSize();
        if (t < 1.55) gameDrawSharedHeart(ctx, gameSceneStep(t, 1, 1.55));
        if (idle) {
            gameDrawStorySpectre(ctx, gamePinkImage, roseX, roseY, roseSize);
            return;
        }

        const enter = gameSceneStep(t, 0, 1.25);
        const capture = gameSceneStep(t, 1.5, 2.55);
        const leave = gameSceneStep(t, 2.85, 4.05);
        const side = Math.min(size * 2.5, width * 0.34);
        const cage = roseSize / GAME_CAGE_GHOST_SCALE;
        const hoverX = Math.min(width - side * 0.56, Math.max(width * 0.6, roseX + side + cage / 2));
        const heldX = Math.max(roseX, hoverX - side * 0.54 - cage / 2);
        const travel = leave * (width + cage - heldX);
        const villainX = hoverX + (1 - enter) * (width + side / 2 - hoverX) + travel;
        const villainY = gameGroundY() - Math.min(height * 0.38, size * 2.6) + Math.sin(t * 3) * size * 0.08;
        const pinkX = roseX + (heldX - roseX) * capture + travel;
        const pinkY = roseY + (gameGroundY() - size * 1.55 - roseY) * capture;
        if (t >= 1.22 && leave < 1) {
            const beam = gameSceneStep(t, 1.22, 1.5);
            const tip = villainX + (pinkX - villainX) * beam;
            const base = villainY + (pinkY - villainY) * beam;
            ctx.fillStyle = 'rgba(255, 54, 220, .28)';
            ctx.beginPath();
            ctx.moveTo(villainX, villainY);
            ctx.lineTo(tip, base - size * 0.55);
            ctx.lineTo(tip, base + size * 0.55);
            ctx.fill();
            gameDrawCurrent(ctx, [[villainX, villainY], [tip, base]], '#ff46cc', size * 0.07);
        }
        gameDrawCaptor(ctx, villainX, villainY, side);
        if (t < 1.9) gameDrawStorySpectre(ctx, gamePinkImage, pinkX, pinkY, roseSize);
        else gameDrawCage(ctx, pinkX, pinkY + cage / 40, cage, 1 - gameSceneStep(t, 1.9, 2.55));
    }

    function gameGlitchCage(box, time) {
        const width = gameCageWidth();
        const reveal = gameSceneStep(time, 0.35, 1);
        return {
            x: box.x + box.w + width * (0.5 - reveal * 0.6),
            y: gameGroundY() - width * 0.88,
            width
        };
    }

    function gameDrawReunion(ctx, cage, t) {
        if (t < GAME_CAGE_OPENS_AT) return;
        const { player } = game;
        const flight = gameSceneStep(t, GAME_CAGE_OPENS_AT, GAME_ROSE_ARRIVES_AT);
        // Start at the exact position and scale used inside the cage.
        const startY = cage.y - cage.width / 40;
        const endY = player.y + player.size / 2;
        const dx = gameRoseX() - cage.x;
        const x = cage.x + dx * flight;
        const arc = Math.min(game.height * 0.14, Math.abs(dx) * 0.25);
        const y = startY + (endY - startY) * flight - Math.sin(Math.PI * flight) * arc;
        gameDrawStorySpectre(ctx, gamePinkImage, x, y, cage.width * GAME_CAGE_GHOST_SCALE);
        if (flight === 1) gameDrawSharedHeart(ctx);
    }

    function gameDraw() {
        const ctx = game.ctx;
        if (!ctx) return;
        ctx.setTransform(game.dpr, 0, 0, game.dpr, 0, 0);
        ctx.clearRect(0, 0, game.width, game.height);
        gameDrawBackground(ctx);
        if (game.phase === 'intro' || (game.phase === 'idle' && !game.introSeen)) gameDrawOpening(ctx);
        const glitch = game.boss && gameLevel().boss === 'glitch';
        const rescue = gameGlitchDefeated();
        const rescueTime = game.reducedMotion ? GAME_RESCUE_SECONDS : game.ending;
        const fall = game.won ? Math.min(1, rescue ? rescueTime / 0.95 : game.ending / 1.6) : 0;
        const box = game.boss && gameBossBox();
        let cage;
        if (box) {
            box.x += (1 - game.boss.entered) * (game.width - box.x + game.player.size);
            if (glitch) {
                const time = rescue ? rescueTime : 0;
                cage = gameGlitchCage(box, time);
                if (time < GAME_CAGE_OPENS_AT) gameDrawCage(ctx, cage.x, cage.y, cage.width, gameSceneStep(time, 0.6, GAME_CAGE_OPENS_AT));
            }
            if (!rescue || fall < 1) gameDrawBoss(ctx, box, fall);
        }
        const draw = {
            orb: gameDrawOrb, wave: gameDrawWave, watch: gameDrawWatch, zone: gameDrawZone, beam: gameDrawBeam,
            obstacle: gameDrawObstacle
        };
        game.entities.forEach((entity) => draw[entity.kind](ctx, entity));
        if (!game.boss && ['ready', 'running', 'paused'].includes(game.phase)) gameDrawProgress(ctx);
        if (['running', 'paused'].includes(game.phase)) game.strikes.forEach((strike) => gameDrawStrike(ctx, strike));
        game.particles.forEach((particle) => {
            ctx.save();
            ctx.globalAlpha = Math.min(1, particle.life * 3);
            ctx.fillStyle = particle.color;
            const pixel = Math.max(1, Math.round(particle.life * 5));
            const x = Math.round(particle.x);
            const y = Math.round(particle.y);
            if (Math.abs(particle.vx) > 35) {
                ctx.fillRect(x - pixel, y, 3 * pixel, pixel);
                ctx.fillRect(x, y - pixel, pixel, 3 * pixel);
                ctx.fillStyle = '#fff3e4';
                ctx.fillRect(x, y, pixel, pixel);
            } else {
                ctx.fillRect(x - pixel, y - pixel, 2 * pixel, 2 * pixel);
            }
            ctx.restore();
        });
        if (rescue) gameDrawReunion(ctx, cage, rescueTime);
        gameDrawPlayer(ctx);
        // Keep the searchlight and other attack effects behind the health counter.
        if (box && fall < 1) gameDrawBossHealth(ctx, box, 1 - fall);
        if (game.hitFlash > 0) {
            ctx.fillStyle = `rgba(213, 72, 79, ${0.18 * game.hitFlash})`;
            ctx.fillRect(0, 0, game.width, game.height);
        }
    }

    function gameFrame(now) {
        const ending = game.phase === 'done' && (game.ending < GAME_ENDING_SECONDS || gameRescuing());
        if (game.phase !== 'running' && !ending) {
            game.raf = null;
            gameDraw();
            return;
        }
        const dt = Math.min(0.05, Math.max(0, (now - game.lastFrameAt) / 1000));
        game.lastFrameAt = now;
        if (ending) {
            gameUpdateEnding(dt);
            gameDraw();
            game.raf = requestAnimationFrame(gameFrame);
            return;
        }
        if (conn.mode === 'direct' && (!hasLiveDetection() || gameSensorTimedOut(now))) {
            gamePause();
            return;
        }
        gameUpdate(dt);
        gameDraw();
        game.raf = requestAnimationFrame(gameFrame);
    }

    function gamePause() {
        // A second disconnect can interrupt recovery while no frames or readings arrive.
        game.steadySince = null;
        // Direct reconnects before its first new motion sample arrives.
        game.waitingForReading = conn.mode === 'direct';
        if (gameBeforeCountdown()) {
            gameStopMusic();
            return;
        }
        if (game.phase !== 'running' && game.phase !== 'ready') return;
        clearTimeout(game.readyTimer);
        gameStopPreview();
        cancelAnimationFrame(game.raf);
        game.raf = null;
        gameStopMusic();
        gameSetPhase('paused', 'NO SIGNAL');
        game.pausedCue = { text: game.cue, action: game.cueAction };
        gameSetCue('Waiting for the sensor');
        gameMsg('The sensor stopped sending readings. The game resumes when they return.');
        gameDraw();
    }

    function gameResume() {
        gameSetCue(game.pausedCue.text, game.pausedCue.action);
        gameRun();
        void gameStartMusic();
        gameStartMotionSound();
    }

    function gameRun() {
        // A boss retry may have paused during the countdown.
        if (game.checkpoint && !game.boss) gameStartBoss();
        gameSetPhase('running');
        gameStopPreview();
        gameMsg(gameLevel().rule);
        game.lastFrameAt = performance.now();
        game.raf = requestAnimationFrame(gameFrame);
    }

    function gameStart() {
        game.reducedMotion = Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
        const checkpoint = game.phase === 'done' ? game.checkpoint : null;
        const restartingFromGameOver = game.phase === 'done';
        if (restartingFromGameOver && gameHasNextLevel()) {
            game.level += 1;
            gameRenderLevel();
        }
        reportGameAbandon('restart');
        void gameLoadBackdrop();
        gameLoadSprites();
        clearTimeout(game.readyTimer);
        cancelAnimationFrame(game.raf);
        gameResizeCanvas();
        gameClearRun();
        game.manualFlight = false;
        if (restartingFromGameOver) gameResetPlayer();
        gameSetFlight(gameSensingActive());
        if (!game.introSeen && !checkpoint) {
            $('.js-game-canvas').focus({ preventScroll: true });
            game.introSeen = true;
            gameSetPhase('intro', 'READY');
            gameMsg('The Glitch is after Rose! Follow it into the ruins to rescue her.');
            gameUpdateStats();
            gameStartPreview();
        } else gamePrepareLevel(checkpoint);
        // Start once on the button gesture, even if a sensor reading ends the tutorial.
        if (gameAudio.track) gameAudio.track.offset = 0;
        void gameStartMusic();
    }

    function gameUpdateIntro() {
        if (game.elapsed >= GAME_INTRO_SECONDS) gamePrepareLevel();
        else if (game.elapsed >= 2.45) gameSetCue('Save Rose!');
        else if (game.elapsed >= 0.85) gameSetCue('The Glitch!');
    }

    function gamePrepareLevel(checkpoint = null) {
        gameSetCue('');
        $('.js-game-canvas').focus({ preventScroll: true });
        if (!checkpoint && !game.tutorialDone.has(connectionInputMode())) gameStartTutorial();
        else gameCountdown(checkpoint);
    }

    function gameCountdown(checkpoint = null) {
        if (checkpoint) Object.assign(game, checkpoint);
        else gameStartCourse();
        gameUpdateStats();
        gameSetPhase('ready', 'GET READY');
        track('game_start', { input_mode: connectionInputMode() });
        if (!gameHasLiveInput()) {
            gamePause();
            return;
        }
        gameStartMotionSound();
        gamePlaySound('start');
        gameStartPreview();
        gameMsg('Spectre is taking off…');
        gameDraw();
        // A sensor that is already silent still gets the full timeout before the first pause.
        game.lastTelemetryAt = performance.now();
        game.readyTimer = setTimeout(() => {
            if (game.phase !== 'ready') return;
            gameRun();
        }, GAME_START_DELAY_MS);
    }

    function gameStartTutorial() {
        game.tutorial = { step: 0, held: 0, waited: 0 };
        gameSetPhase('tutorial', 'WARM UP');
        gameShowTutorialStep(false);
        gameUpdateStats();
        gameStartPreview();
    }

    function gameShowTutorialStep(hint) {
        const step = GAME_TUTORIAL[game.tutorial.step];
        const demo = connectionInputMode() === 'demo';
        const text = demo ? step.demo : hint ? step.hint : step.text;
        gameSetCue(text);
        gameMsg('Warm up: learn to fly and land before the level starts.');
    }

    function gameUpdateTutorial(dt) {
        const { tutorial } = game;
        const step = GAME_TUTORIAL[tutorial.step];
        const target = step.flying ? gameFlightY() : gameGroundY() - game.player.size;
        const reached = game.flightActive === step.flying
            && Math.abs(game.player.y - target) < game.player.size * 0.2;
        tutorial.held = reached ? tutorial.held + dt : 0;
        const waited = tutorial.waited;
        tutorial.waited += dt;
        if (tutorial.held < GAME_TUTORIAL_HOLD_SECONDS) {
            if (waited < GAME_TUTORIAL_HINT_SECONDS && tutorial.waited >= GAME_TUTORIAL_HINT_SECONDS) {
                gameShowTutorialStep(true);
            }
            return;
        }
        gamePlaySound('orb');
        game.tutorial = { step: tutorial.step + 1, held: 0, waited: 0 };
        if (game.tutorial.step < GAME_TUTORIAL.length) gameShowTutorialStep(false);
        else gameEndTutorial();
    }

    function gameEndTutorial() {
        game.tutorialDone.add(connectionInputMode());
        gameSetCue('');
        $('.js-game-canvas').focus({ preventScroll: true });
        gameCountdown();
    }

    function gameSecondaryAction() {
        if (game.phase === 'intro') gamePrepareLevel();
        else if (game.phase === 'tutorial') gameEndTutorial();
        else if (gameRescuing()) gameShowRescueResult();
        else if (game.phase === 'done') {
            gameReset();
            $('.js-game-start').focus({ preventScroll: true });
        }
    }

    function gameDemoFlight(active, event) {
        if (conn.mode !== 'demo' || (active && game.phase === 'done')) return;
        if (event) event.preventDefault();
        game.manualFlight = active;
        demoInputEnergy = active ? 1 : 0;
        gameSetFlight(active);
        gameStartPreview();
    }

    function gameInit() {
        bindGameThresholdControls();
        const canvas = $('.js-game-canvas');
        $('.js-game-start').addEventListener('click', () => gameStart());
        $('.js-game-secondary').addEventListener('click', gameSecondaryAction);
        GAME_LEVELS.forEach((level, index) => {
            $('.js-game-level' + (index + 1)).addEventListener('click', () => gameSelectLevel(index + 1));
        });
        $('.js-game-fullscreen').addEventListener('click', gameToggleFullscreen);
        $('.js-game-sound').addEventListener('click', gameToggleSound);
        canvas.addEventListener('pointerdown', (event) => {
            if (canvas.setPointerCapture) canvas.setPointerCapture(event.pointerId);
            gameDemoFlight(true, event);
        });
        canvas.addEventListener('pointerup', (event) => gameDemoFlight(false, event));
        canvas.addEventListener('pointercancel', (event) => gameDemoFlight(false, event));
        const handleFlightKey = (event) => {
            if (route !== 'tool-game' || (event.key !== ' ' && event.key !== 'ArrowUp')) return;
            if (game.phase !== 'done') event.preventDefault();
            gameDemoFlight(event.type === 'keydown');
        };
        const releaseFlight = () => {
            if (game.manualFlight) gameDemoFlight(false);
        };
        canvas.addEventListener('keydown', handleFlightKey);
        canvas.addEventListener('keyup', handleFlightKey);
        canvas.addEventListener('blur', releaseFlight);
        window.addEventListener('blur', releaseFlight);
        window.addEventListener('resize', gameResizeCanvas);
        window.addEventListener('storage', (event) => {
            if (event.key !== null && event.key !== GAME_RECORDS_KEY) return;
            if (event.storageArea && event.storageArea !== window.localStorage) return;
            // clear() has no key. Discard cached records on both clear() and removeItem().
            if (event.key === null || event.newValue === null) game.records = null;
            gameLoadRecords();
            gameUpdateStats();
        });
        document.addEventListener('fullscreenchange', gameOnFullscreenChange);
        document.addEventListener('webkitfullscreenchange', gameOnFullscreenChange);
        gameGhostImage.addEventListener('load', gameDraw);
        gamePinkImage.addEventListener('load', gameDraw);
        gameRenderSoundControl();
        gameSyncFullscreenButton();
        gameRenderLevel();
        gameMsg(gameLevel().goal);
        gameUpdateStats();
        gameResetPlayer();
    }
