import { useReducedMotion } from 'motion/react'

// The home hero's centrepiece: an unbranded SkinIQ serum bottle tipping over and pouring a stream of
// clear gel into a pool. Drawn here (no photo). SMIL animations, because the bottle has to turn
// around its own origin and the stream has to grow from the bottle's mouth.
//
// Scene: viewBox 1000 x 1600, anchored to the bottom of the hero (xMidYMax meet).
// The bottle is drawn upright around (0, 0) with its mouth at (0, -290), scaled by SCALE and turned
// TILT degrees about (CX, CY), which puts the mouth at about (500, 700), just left of the centre line.
const TILT = 140
const START = 96
const SCALE = 1.4
const CX = 240
const CY = 389
const MOUTH = { x: 500, y: 700 }
const POOL_Y = 1478

const STREAM =
  'M 474 692 C 510 736, 538 792, 543 884 C 547 964, 545 1084, 544 1204 L 543 1476 ' +
  'L 563 1476 L 564 1204 C 565 1084, 566 964, 562 884 C 557 780, 532 720, 514 680 Z'
const CORE = 'M 494 694 C 526 742, 549 800, 553 892 C 556 980, 554 1120, 553 1476'
const POOL_X = 553

export function PouringBottle() {
  const reduce = useReducedMotion()
  const anim = !reduce
  return (
    <svg viewBox="0 0 1000 1600" preserveAspectRatio="xMidYMax meet" aria-hidden="true" focusable="false"
      className="pointer-events-none absolute inset-0 h-full w-full">
      <defs>
        <linearGradient id="pb-glass" x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor="#C9D6EA" />
          <stop offset="0.18" stopColor="#F6F8FC" />
          <stop offset="0.34" stopColor="#FFFFFF" />
          <stop offset="0.7" stopColor="#E3EAF4" />
          <stop offset="1" stopColor="#AFC1DD" />
        </linearGradient>
        <linearGradient id="pb-neck" x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor="#B9C9E2" />
          <stop offset="0.35" stopColor="#FFFFFF" />
          <stop offset="1" stopColor="#9FB4D6" />
        </linearGradient>
        <linearGradient id="pb-label" x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor="#2E4C7E" />
          <stop offset="0.35" stopColor="#3F62A0" />
          <stop offset="1" stopColor="#2A4675" />
        </linearGradient>
        <linearGradient id="pb-gel" x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor="#FFFFFF" stopOpacity="0.95" />
          <stop offset="0.3" stopColor="#E8F0FB" stopOpacity="0.6" />
          <stop offset="0.7" stopColor="#D4E1F4" stopOpacity="0.55" />
          <stop offset="1" stopColor="#FFFFFF" stopOpacity="0.9" />
        </linearGradient>
        <radialGradient id="pb-pool" cx="0.5" cy="0.45" r="0.5">
          <stop offset="0" stopColor="#FFFFFF" stopOpacity="0.85" />
          <stop offset="0.6" stopColor="#E5EDF8" stopOpacity="0.55" />
          <stop offset="1" stopColor="#E5EDF8" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="pb-shadow" cx="0.5" cy="0.5" r="0.5">
          <stop offset="0" stopColor="#17233A" stopOpacity="0.28" />
          <stop offset="1" stopColor="#17233A" stopOpacity="0" />
        </radialGradient>
        <clipPath id="pb-reveal">
          <rect x="0" y="0" width="1000" height={anim ? 0 : 1600}>
            {anim && <animate attributeName="height" from="0" to="1600" begin="0.85s" dur="0.9s" fill="freeze"
              calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.6 1" />}
          </rect>
        </clipPath>
      </defs>

      {/* Pool and ripples where the stream lands */}
      <g opacity={anim ? 0 : 1}>
        {anim && <animate attributeName="opacity" from="0" to="1" begin="1.45s" dur="0.5s" fill="freeze" />}
        <ellipse cx={POOL_X} cy={POOL_Y + 6} rx="230" ry="34" fill="url(#pb-pool)" />
        {anim && [0, 0.8, 1.6].map((delay) => (
          <ellipse key={delay} cx={POOL_X} cy={POOL_Y} rx="40" ry="7" fill="none" stroke="#FFFFFF" strokeWidth="2.5" opacity="0">
            <animate attributeName="rx" values="30;200" dur="2.4s" begin={`${1.6 + delay}s`} repeatCount="indefinite" />
            <animate attributeName="ry" values="5;30" dur="2.4s" begin={`${1.6 + delay}s`} repeatCount="indefinite" />
            <animate attributeName="opacity" values="0.9;0" dur="2.4s" begin={`${1.6 + delay}s`} repeatCount="indefinite" />
          </ellipse>
        ))}
      </g>

      {/* The stream of gel, revealed from the mouth downwards */}
      <g clipPath="url(#pb-reveal)">
        <path d={STREAM} fill="url(#pb-gel)" />
        <path d={STREAM} fill="none" stroke="#FFFFFF" strokeOpacity="0.8" strokeWidth="1.5" />
        <path d={CORE} fill="none" stroke="#FFFFFF" strokeWidth="4" strokeLinecap="round" strokeDasharray="46 120" opacity="0.9">
          {anim && <animate attributeName="stroke-dashoffset" from="0" to="-166" dur="0.7s" repeatCount="indefinite" />}
        </path>
        <path d={CORE} fill="none" stroke="#C3D3EC" strokeWidth="2" strokeLinecap="round" strokeDasharray="18 70"
          transform="translate(-5 0)" opacity="0.9">
          {anim && <animate attributeName="stroke-dashoffset" from="0" to="-88" dur="0.5s" repeatCount="indefinite" />}
        </path>
        {anim && [0, 0.55, 1.1].map((delay, i) => (
          <circle key={delay} cx={536 + i * 16} cy="900" r={4 + i} fill="#FFFFFF" opacity="0">
            <animate attributeName="cy" values="880;1460" dur="1.65s" begin={`${1.8 + delay}s`} repeatCount="indefinite"
              calcMode="spline" keyTimes="0;1" keySplines="0.5 0 1 1" />
            <animate attributeName="opacity" values="0;0.95;0.95;0" keyTimes="0;0.1;0.85;1" dur="1.65s"
              begin={`${1.8 + delay}s`} repeatCount="indefinite" />
          </circle>
        ))}
      </g>

      {/* Soft shadow the bottle casts on the haze behind it */}
      <ellipse cx={CX + 60} cy={CY + 80} rx="330" ry="150" fill="url(#pb-shadow)" transform={`rotate(-38 ${CX + 40} ${CY + 60})`} />

      {/* The bottle */}
      <g transform={`translate(${CX} ${CY})`}>
        <g transform={`rotate(${TILT})`}>
          {anim && <animateTransform attributeName="transform" type="rotate" values={`${START};${TILT}`} dur="1.1s"
            fill="freeze" calcMode="spline" keyTimes="0;1" keySplines="0.16 1 0.3 1" />}
          <g transform={`scale(${SCALE})`}><Bottle /></g>
        </g>
      </g>
      {/* A bead of gel hanging at the lip */}
      <circle cx={MOUTH.x - 10} cy={MOUTH.y - 8} r="13" fill="#FFFFFF" opacity={anim ? 0 : 0.85}>
        {anim && <animate attributeName="opacity" from="0" to="0.85" begin="0.9s" dur="0.3s" fill="freeze" />}
      </circle>
    </svg>
  )
}

/** Upright bottle around (0, 0): body -150..270, shoulders, neck, lip with the mouth at y = -290. */
function Bottle() {
  return (
    <g>
      {/* body with rounded shoulders */}
      <path d="M -130 -60 C -130 -125, -95 -150, -40 -170 L -40 -212 L 40 -212 L 40 -170 C 95 -150, 130 -125, 130 -60
               L 130 236 Q 130 270, 96 270 L -96 270 Q -130 270, -130 236 Z"
        fill="url(#pb-glass)" stroke="#9DB2D4" strokeWidth="2" />
      {/* gel inside, settled against the shoulder (the lowest point once tipped) */}
      <path d="M -126 -60 C -126 -120, -92 -146, -40 -166 L -40 -200 L 40 -200 L 40 -166 C 92 -146, 126 -120, 126 -60 L 126 -10
               C 60 -2, -40 -30, -126 0 Z" fill="#DDE8F7" opacity="0.75" />
      {/* label, turned upside down so it reads the right way up once the bottle is tipped */}
      <g transform="rotate(180 0 105)">
      <rect x="-104" y="-2" width="208" height="214" rx="14" fill="url(#pb-label)" />
      <text x="0" y="82" textAnchor="middle" fill="#FFFFFF" fontFamily="'Bodoni Moda', serif" fontSize="58" letterSpacing="-2">SkinIQ</text>
      <line x1="-62" x2="62" y1="108" y2="108" stroke="#FFFFFF" strokeOpacity="0.5" strokeWidth="1.5" />
      <text x="0" y="138" textAnchor="middle" fill="#FFFFFF" fontFamily="'Hanken Grotesk Variable', sans-serif" fontSize="19" letterSpacing="1">
        Hydrating essence
      </text>
      <text x="0" y="184" textAnchor="middle" fill="#FFFFFF" fillOpacity="0.75" fontFamily="'IBM Plex Mono', monospace" fontSize="14">
        150 ml
      </text>
      </g>
      {/* glass highlights */}
      <path d="M -104 -70 C -104 -110, -82 -130, -52 -144" fill="none" stroke="#FFFFFF" strokeWidth="9" strokeLinecap="round" opacity="0.9" />
      <rect x="-118" y="-40" width="12" height="262" rx="6" fill="#FFFFFF" opacity="0.75" />
      <rect x="108" y="-30" width="6" height="240" rx="3" fill="#FFFFFF" opacity="0.35" />
      {/* neck and lip */}
      <rect x="-44" y="-276" width="88" height="70" rx="6" fill="url(#pb-neck)" stroke="#9DB2D4" strokeWidth="2" />
      <rect x="-52" y="-292" width="104" height="22" rx="8" fill="url(#pb-neck)" stroke="#9DB2D4" strokeWidth="2" />
      <rect x="-30" y="-270" width="8" height="58" rx="4" fill="#FFFFFF" opacity="0.8" />
    </g>
  )
}
