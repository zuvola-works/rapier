use rapier3d::{
    control::{CharacterLength, EffectiveCharacterMovement, KinematicCharacterController},
    prelude::*,
};

const DT: f32 = 0.016667;
const OFFSET: f32 = 0.05;
// Keep the recorded coordinates and translations verbatim; the Vector
// component type supplies the rounding (including for f64 diagnostic copies).
#[allow(clippy::excessive_precision)]
const CENTER_A: Vector = Vector::new(0.9000000953674316, 2.800100088119507, -3.9379653930664062);
#[allow(clippy::excessive_precision)]
const CENTER_B: Vector = Vector::new(0.9000000953674316, 2.800100088119507, -7.730320930480957);
#[allow(clippy::excessive_precision)]
const REQUEST_A: Vector = Vector::new(
    -1.0877759137883913e-8,
    -0.054502181708812714,
    0.2666719853878021,
);
#[allow(clippy::excessive_precision)]
const REQUEST_B: Vector = Vector::new(
    -4.148530408087936e-9,
    -0.054502181708812714,
    0.2666719853878021,
);
const SNAP: Option<CharacterLength> = Some(CharacterLength::Absolute(0.1));

fn floor() -> ColliderBuilder {
    ColliderBuilder::cuboid(16.0, 0.5, 26.0).translation(Vector::new(0.0, -0.5, -6.0))
}

fn move_capsule(
    obstacles: Vec<ColliderBuilder>,
    center: Vector,
    desired: Vector,
    snap: Option<CharacterLength>,
) -> EffectiveCharacterMovement {
    let bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let handles: Vec<_> = obstacles.into_iter().map(|c| colliders.insert(c)).collect();
    let mut broad_phase = BroadPhaseBvh::new();
    broad_phase.update(
        &IntegrationParameters {
            dt: DT,
            ..Default::default()
        },
        &colliders,
        &bodies,
        &handles,
        &[],
        &mut Vec::new(),
    );
    let narrow_phase = NarrowPhase::new();
    let queries = broad_phase.as_query_pipeline(
        narrow_phase.query_dispatcher(),
        &bodies,
        &colliders,
        QueryFilter::default(),
    );
    let controller = KinematicCharacterController {
        offset: CharacterLength::Absolute(OFFSET),
        snap_to_ground: snap,
        autostep: None,
        max_slope_climb_angle: std::f32::consts::FRAC_PI_4,
        min_slope_slide_angle: std::f32::consts::FRAC_PI_4,
        ..Default::default()
    };
    controller.move_shape(
        DT,
        &queries,
        &Capsule::new_y(1.75, 1.0),
        &Pose::from_translation(center),
        desired,
        |collision| {
            eprintln!(
                "hit={:?}, remaining={:?}",
                collision.hit, collision.translation_remaining
            );
        },
    )
}

fn check_flat(center: Vector, request: Vector, snap: Option<CharacterLength>) {
    let horizontal = move_capsule(vec![floor()], center, request.with_y(0.0), snap);
    let combined = move_capsule(vec![floor()], center, request, snap);
    eprintln!("center={center:?} request={request:?} snap={snap:?}");
    eprintln!("horizontal={horizontal:?} combined={combined:?}");

    assert!((horizontal.translation.z - request.z).abs() < 0.001);
    assert!(combined.grounded);
    assert!(combined.translation.y.abs() < 0.001);
    assert!(
        (combined.translation.z - request.z).abs() < 0.001,
        "flat ground discarded horizontal motion: {combined:?}"
    );
}

#[test]
fn flat_a_with_snap() {
    check_flat(CENTER_A, REQUEST_A, SNAP);
}

#[test]
fn flat_a_without_snap() {
    check_flat(CENTER_A, REQUEST_A, None);
}

#[test]
fn flat_b_with_snap() {
    check_flat(CENTER_B, REQUEST_B, SNAP);
}

#[test]
fn flat_b_without_snap() {
    check_flat(CENTER_B, REQUEST_B, None);
}

#[test]
fn wall_still_blocks_forward_motion() {
    let wall_position = Vector::new(0.0, 3.0, CENTER_A.z + 1.65);
    let wall = ColliderBuilder::cuboid(5.0, 5.0, 0.5).translation(wall_position);
    let result = move_capsule(vec![floor(), wall], CENTER_A, REQUEST_A.with_y(0.0), SNAP);
    eprintln!("wall={result:?}");
    // The near face is 1.15 units ahead. Radius 1.0 and offset 0.05 leave 0.10.
    assert!((result.translation.z - 0.1).abs() < 0.005, "{result:?}");
}

fn gravity_on_slope(angle: f32) -> EffectiveCharacterMovement {
    let normal = Vector::new(0.0, angle.cos(), angle.sin());
    // The top surface passes through the origin, descending toward +Z.
    let ramp = ColliderBuilder::cuboid(16.0, 0.5, 26.0)
        .rotation(Vector::X * angle)
        .translation(-normal * 0.5);
    let center = normal * (1.0 + 1.75 * angle.cos() + OFFSET + 0.0001);
    move_capsule(
        vec![ramp],
        center,
        Vector::new(0.0, -0.2, 0.0),
        Some(CharacterLength::Absolute(0.1)),
    )
}

#[test]
fn shallow_slope_resists_gravity_only_sliding() {
    let result = gravity_on_slope(20.0_f32.to_radians());
    eprintln!("shallow slope={result:?}");
    assert!(result.grounded, "{result:?}");
    assert!(result.translation.z.abs() < 0.005, "{result:?}");
}

#[test]
fn steep_slope_allows_gravity_only_sliding() {
    let result = gravity_on_slope(60.0_f32.to_radians());
    eprintln!("steep slope={result:?}");
    assert!(result.translation.z > 0.02, "{result:?}");
}

#[test]
fn repeated_flat_ground_motion_remains_grounded_and_clear_of_floor() {
    for (initial, request) in [(CENTER_A, REQUEST_A), (CENTER_B, REQUEST_B)] {
        for snap in [SNAP, None] {
            let mut center = initial;
            for step in 0..120 {
                let sign = if (step / 30) % 2 == 0 { 1.0 } else { -1.0 };
                let desired = Vector::new(request.x * sign, request.y, request.z * sign);
                let result = move_capsule(vec![floor()], center, desired, snap);
                center += result.translation;
                assert!(result.grounded, "step={step}, center={center:?}");
                assert!(
                    result.translation.z * sign > request.z * 0.95,
                    "step={step}, result={result:?}"
                );
                // The capsule extends 2.75 units below its center.
                // Preserve separation from the floor, allowing roundoff.
                assert!(center.y >= 2.75 - 0.001, "step={step}, center={center:?}");
                assert!(
                    center.y <= initial.y + OFFSET,
                    "step={step}, center={center:?}"
                );
            }
        }
    }
}

#[test]
fn wall_blocks_combined_downward_and_forward_motion() {
    for (center, request) in [(CENTER_A, REQUEST_A), (CENTER_B, REQUEST_B)] {
        for snap in [SNAP, None] {
            let wall_position = Vector::new(0.0, 3.0, center.z + 1.65);
            let wall = ColliderBuilder::cuboid(5.0, 5.0, 0.5).translation(wall_position);
            let result = move_capsule(vec![floor(), wall], center, request, snap);
            assert!(result.grounded, "{result:?}");
            assert!((result.translation.z - 0.1).abs() < 0.005, "{result:?}");
        }
    }
}
