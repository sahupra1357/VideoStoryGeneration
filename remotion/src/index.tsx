import React from 'react';
import {AbsoluteFill, Audio, Composition, interpolate, OffthreadVideo, Sequence, staticFile, useCurrentFrame} from 'remotion';
import {registerRoot} from 'remotion';

type Scene = {file: string; startFrame: number; durationFrames: number; transition: string};
type Caption = {text: string; startFrame: number; durationFrames: number};
type Props = {fps: number; durationFrames: number; scenes: Scene[]; captions: Caption[]};

const SceneClip: React.FC<{scene: Scene}> = ({scene}) => {
  const frame = useCurrentFrame();
  const fade = Math.min(9, Math.floor(scene.durationFrames / 4));
  const opacity = scene.transition.toLowerCase().includes('fade')
    ? interpolate(frame, [0, fade, scene.durationFrames - fade, scene.durationFrames - 1], [0, 1, 1, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'})
    : 1;
  return <OffthreadVideo src={staticFile(`project/animation/${scene.file}`)}
    style={{width: '100%', height: '100%', objectFit: 'cover', opacity}} />;
};

const Studio: React.FC<Props> = ({scenes, captions}) => <AbsoluteFill style={{backgroundColor: '#08121c'}}>
  {scenes.map((scene) => <Sequence key={scene.file} from={scene.startFrame} durationInFrames={scene.durationFrames}>
    <SceneClip scene={scene} />
  </Sequence>)}
  <Audio src={staticFile('project/audio/narration.wav')} />
  <Audio src={staticFile('project/audio/background_music.wav')} volume={0.063} />
  <Audio src={staticFile('project/audio/sound_effects/environment.wav')} volume={0.04} />
  {captions.map((caption, i) => <Sequence key={i} from={caption.startFrame} durationInFrames={caption.durationFrames}>
    <AbsoluteFill style={{justifyContent: 'flex-end', alignItems: 'center', padding: '0 80px 260px'}}>
      <div style={{fontFamily: 'Caveat, sans-serif', fontSize: 78, lineHeight: 1.05, fontWeight: 700,
        textAlign: 'center', color: 'white', textShadow: '0 3px 14px #000, 0 0 3px #000'}}>{caption.text}</div>
    </AbsoluteFill>
  </Sequence>)}
</AbsoluteFill>;

const Smoke: React.FC = () => <AbsoluteFill style={{backgroundColor: '#172831', color: 'white',
  alignItems: 'center', justifyContent: 'center', fontSize: 72}}>REMOTION SMOKE TEST</AbsoluteFill>;

const Root: React.FC = () => <>
  <Composition<Props>
    id="VideoStudio" component={Studio} width={1080} height={1920} fps={30} durationInFrames={1800}
    defaultProps={{fps: 30, durationFrames: 1800, scenes: [], captions: []}}
    calculateMetadata={({props}) => ({durationInFrames: props.durationFrames, fps: props.fps})}
  />
  <Composition id="Smoke" component={Smoke} width={270} height={480} fps={30} durationInFrames={30} />
</>;

registerRoot(Root);
