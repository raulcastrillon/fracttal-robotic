# Contributing to FracttalRobotic

## Branch Strategy

```
main
 └── develop
      ├── feature/robot-motors
      ├── feature/visual-slam
      ├── feature/navigation-nav2
      ├── feature/patrol-waypoints
      └── experiment/jetson-migration
```

## Workflow

1. Branch off `develop` — never commit directly to `main`
2. Name your branch: `feature/description` or `fix/description`
3. Commit messages in English, imperative: `Add motor controller for RaspRover PT`
4. Open PR to `develop` when ready
5. `main` only receives merges from `develop` after testing

## Commit Convention

```
feat: add motor control for TB6612FNG
fix: servo trembling on idle — release PWM after move
docs: update hardware wiring for PCA9685
test: add unit test for WiFi portal GPIO detection
```

## Hardware Testing

Always test on real hardware before PR. Document:
- Robot model used
- Pi version
- Any wiring changes needed
